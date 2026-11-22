"""Export BSRoformerSW to the fp32 one-stem (vocals) ONNX mask graph.

Graph boundary: in = complex STFT of one 588800-sample chunk, (4100, 1151)
f32 with re/im row pairs; out = the single vocals stem's complex mask,
(4100, 1, 1151) f32, same row order. Static T=1151, no dynamic axes;
dynamo export only (the legacy exporter OOMs at T=1151).
num_stems=1: the checkpoint's vocals head (mask_estimators.3.*; ckpt stem
order bass, drums, other, vocals, guitar, piano) is remapped to
mask_estimators.0.* and the other stems' mask keys dropped before a
strict load. The dynamo exporter drops the RMSNorm `+ 1e-12` (NaN on
zero-padded chunk tails), so Add(mean, 1e-12) is re-inserted before each
of the 111 norm Sqrt sites post-export; the patch count and the saved
file's count must both equal 111.

Usage:
  python export/to_vocals_fp32.py --ckpt BS-Rofo-SW-Fixed.ckpt \
      --yaml BS-Rofo-SW-Fixed.yaml --out bs_roformer_sw6_vocals.onnx \
      [--ref bs_roformer_sw6.onnx]
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BSRoformerSW  # noqa: E402

T = 1151  # frame count per 588800-sample chunk
OPSET = 17  # torch 2.15 dynamo implements 18; down-conversion unsupported
IN_NAME = "stft_chunk"
OUT_NAME = "masks"
NUM_STEMS = 1
VOCALS_STEM = 3  # ckpt stem order 0..5 = bass, drums, other, vocals, guitar, piano
EPS = 1e-12
EPS_SITES_EXPECTED = 111  # 62 band-split + 24 block sub-layers + 1 final norm
EPS_INIT_NAME = "rmsnorm_eps_1e-12"


def _build_model(path: str, num_stems: int) -> BSRoformerSW:
    """Mirror of BSRoformerSW.from_yaml with a num_stems override.

    from_yaml reads num_stems from the yaml (=6); the one-stem model
    needs the identical construction with num_stems=1.
    """
    import yaml

    with open(path) as f:
        cfg = yaml.full_load(f)["model"]
    return BSRoformerSW(
        dim=int(cfg["dim"]),
        depth=int(cfg["depth"]),
        heads=int(cfg["heads"]),
        dim_head=int(cfg["dim_head"]),
        mlp_expansion_factor=int(cfg["mlp_expansion_factor"]),
        num_stems=num_stems,
        freqs_per_bands=tuple(int(x) for x in cfg["freqs_per_bands"]),
        mask_estimator_depth=int(cfg["mask_estimator_depth"]),
        skip_connection=bool(cfg.get("skip_connection", False)),
        attn_dropout=float(cfg.get("attn_dropout", 0.1)),
        ff_dropout=float(cfg.get("ff_dropout", 0.1)),
    )


def _remap_vocals_state_dict(sd: dict, vocals: int = VOCALS_STEM) -> tuple[dict, int]:
    """Rename the vocals mask head for a num_stems=1 model.

    `mask_estimators.{vocals}.*` -> `mask_estimators.0.*`; the other
    stems' mask keys are dropped; all other keys are kept unchanged.
    Returns (new_state_dict, n_dropped).
    """
    out, dropped = {}, 0
    for k, v in sd.items():
        if k.startswith("mask_estimators."):
            stem = int(k.split(".", 2)[1])
            if stem == vocals:
                out["mask_estimators.0." + k.split(".", 2)[2]] = v
            else:
                dropped += 1
        else:
            out[k] = v
    return out, dropped


def _patch_rmsnorm_eps(model: onnx.ModelProto) -> int:
    """Re-insert the RMSNorm `+ eps` Add that the dynamo exporter dropped.

    Expects the unpatched dynamo graph: every norm Sqrt is fed directly
    by a ReduceMean (mean of x^2). For each such site, in graph order,
    inserts Add(mean_out, `rmsnorm_eps_1e-12`) -> `{mean_out}_plus_eps`
    immediately before the Sqrt (topological order) and rewires the
    Sqrt. Without the patch, zero-padded chunk tails produce NaN.
    Returns the number of patched sites; raises SystemExit if a Sqrt is
    not fed by a ReduceMean (not the unpatched dynamo graph).
    """
    g = model.graph
    node_by_out = {o: n for n in g.node for o in n.output if o}
    init_names = {i.name for i in g.initializer}
    if EPS_INIT_NAME not in init_names:
        g.initializer.append(
            onnx.numpy_helper.from_array(np.array(EPS, dtype=np.float32), EPS_INIT_NAME)
        )
    patched = inserted = 0
    for idx, n in enumerate(list(g.node)):
        if n.op_type != "Sqrt":
            continue
        src = node_by_out.get(n.input[0])
        if src is None or src.op_type != "ReduceMean":
            raise SystemExit(
                f"eps patch: Sqrt {n.name!r} is not fed by a ReduceMean "
                f"(got {src.op_type if src is not None else 'graph input/initializer'}) — "
                "graph does not look like the unpatched dynamo export; aborting"
            )
        mean_out = n.input[0]
        add = onnx.helper.make_node(
            "Add", [mean_out, EPS_INIT_NAME], [f"{mean_out}_plus_eps"], name=f"node_add_eps_{patched}"
        )
        n.input[0] = f"{mean_out}_plus_eps"
        g.node.insert(idx + inserted, add)
        inserted += 1
        patched += 1
    return patched


def _count_eps_sites(model: onnx.ModelProto) -> int:
    """Count eps sites: Sqrt <- Add(<-ReduceMean, const 1e-12)."""
    g = model.graph
    node_by_out = {o: n for n in g.node for o in n.output if o}
    inits = {i.name: i for i in g.initializer}
    eps = 0
    for n in g.node:
        if n.op_type != "Sqrt":
            continue
        src = node_by_out.get(n.input[0])
        if src is None or src.op_type != "Add" or len(src.input) != 2:
            continue
        const, mean = (src.input[1], src.input[0]) if src.input[1] in inits else (src.input[0], src.input[1])
        if const not in inits:
            continue
        cv = onnx.numpy_helper.to_array(inits[const]).ravel()
        if np.any(np.abs(cv - EPS) < 1e-15) and mean in node_by_out \
                and node_by_out[mean].op_type == "ReduceMean":
            eps += 1
    return eps


def _opsets(model: onnx.ModelProto):
    return sorted((int(o.version), o.domain if o.domain else "ai.onnx") for o in model.opset_import)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="BS-Rofo-SW-Fixed.ckpt")
    ap.add_argument("--yaml", type=Path, required=True, help="BS-Rofo-SW-Fixed.yaml")
    ap.add_argument("--out", type=Path, required=True, help="output .onnx path")
    ap.add_argument("--ref", type=Path, default=None,
                    help="6-stem reference .onnx (bs_roformer_sw6.onnx); when given, "
                         "the artifact's opset_import must match it")
    args = ap.parse_args()

    torch.set_num_threads(14)

    model = _build_model(str(args.yaml), NUM_STEMS)
    print(f"model built from yaml (num_stems={NUM_STEMS} override)", flush=True)

    sd = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
    n_ckpt_keys = len(sd)
    sd1, n_dropped = _remap_vocals_state_dict(sd)
    del sd  # peak-RAM guard: drop the duplicate
    gc.collect()
    model_keys = set(model.state_dict().keys())
    only_ckpt = sorted(set(sd1) - model_keys)
    only_model = sorted(model_keys - set(sd1))
    if only_ckpt or only_model:
        raise SystemExit(
            f"state-dict key mismatch after vocals remap: "
            f"only_in_ckpt={only_ckpt[:5]} ({len(only_ckpt)}), "
            f"only_in_model={only_model[:5]} ({len(only_model)})"
        )
    # strict=True raises on any missing/unexpected key
    model.load_state_dict(sd1, strict=True)
    del sd1
    gc.collect()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"ckpt loaded: {n_ckpt_keys} keys in; vocals remap mask_estimators.{VOCALS_STEM}.* -> "
        f"mask_estimators.0.*; {n_dropped} mask keys dropped (other stems); "
        f"strict: {len(model_keys)} keys, {n_params:,} params",
        flush=True,
    )

    x = torch.randn(4100, T, dtype=torch.float32)
    # optimize=False: the exporter's ONNX optimizer can drop the RMSNorm
    # `+ eps` (re-inserted by the post-export patch below).
    torch.onnx.export(
        model,
        (x,),
        str(args.out),
        input_names=[IN_NAME],
        output_names=[OUT_NAME],
        opset_version=OPSET,
        dynamo=True,
        optimize=False,
    )
    print("torch.onnx.export done (dynamo=True, optimize=False)", flush=True)

    # The dynamo export above dropped `+ 1e-12` from every RMSNorm;
    # re-insert Add(mean, 1e-12) before each norm Sqrt. Without the patch,
    # zero-padded chunk tails produce NaN.
    m = onnx.load(str(args.out))
    n_patched = _patch_rmsnorm_eps(m)
    if n_patched != EPS_SITES_EXPECTED:
        raise SystemExit(
            f"eps patch: patched {n_patched} norm Sqrt sites, expected {EPS_SITES_EXPECTED}"
        )
    onnx.save(m, str(args.out))
    del m
    gc.collect()
    print(f"eps patch: {n_patched} sites (== {EPS_SITES_EXPECTED}) saved", flush=True)

    onnx_model = onnx.load(str(args.out))
    opsets = _opsets(onnx_model)
    print(
        f"graph: node_count={len(onnx_model.graph.node)}, opset_import={opsets}, "
        f"size={args.out.stat().st_size:,} B",
        flush=True,
    )

    onnx.checker.check_model(onnx_model, full_check=True)
    print("onnx.checker: PASS (full_check=True)", flush=True)

    eps_sites = _count_eps_sites(onnx_model)
    if eps_sites != EPS_SITES_EXPECTED:
        raise SystemExit(
            f"eps site count in saved artifact: {eps_sites}, expected {EPS_SITES_EXPECTED} "
            "(Sqrt <- Add(ReduceMean, 1e-12))"
        )
    print(f"eps sites in saved artifact: {eps_sites} (== {EPS_SITES_EXPECTED})", flush=True)

    if args.ref is not None:
        ref_opsets = _opsets(onnx.load(str(args.ref)))
        if opsets != ref_opsets:
            raise SystemExit(
                f"opset mismatch vs reference {args.ref.name}: {opsets} != {ref_opsets}"
            )
        print(f"opset match with {args.ref.name}: {opsets}", flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 14
    sess = ort.InferenceSession(str(args.out), so)
    for i in sess.get_inputs():
        print(f"  input  name={i.name!r} shape={i.shape} type={i.type}", flush=True)
    for o in sess.get_outputs():
        print(f"  output name={o.name!r} shape={o.shape} type={o.type}", flush=True)
    ins = {i.name: (list(i.shape), i.type) for i in sess.get_inputs()}
    outs = {o.name: (list(o.shape), o.type) for o in sess.get_outputs()}
    del sess
    if IN_NAME not in ins or ins[IN_NAME][0] != [4100, T] or "float" not in ins[IN_NAME][1]:
        raise SystemExit(f"I/O contract: unexpected input {ins}")
    if (
        OUT_NAME not in outs
        or outs[OUT_NAME][0] != [4100, NUM_STEMS, T]
        or "float" not in outs[OUT_NAME][1]
    ):
        raise SystemExit(f"I/O contract: unexpected output {outs}")
    print(
        f"I/O contract OK: {IN_NAME} (4100,{T}) f32 -> {OUT_NAME} (4100,{NUM_STEMS},{T}) f32",
        flush=True,
    )

    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
