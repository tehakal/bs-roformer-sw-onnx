"""Export BSRoformerSW (BS-Rofo-SW-Fixed) to a float32 6-stem ONNX mask graph.

Graph boundary: in = complex STFT of one 588800-sample chunk, (4100, 1151)
f32 with re/im row pairs; out = 6 stems x complex masks, (4100, 6, 1151)
f32, same row order. STFT/ISTFT live in the inference package, not in the
graph. Static T=1151, no dynamic axes.

Notes (verified in the export experiment):
  - dynamo path only: the legacy (dynamo=False) exporter OOMs at T=1151 on
    a 16 GB host (the TorchScript tracer retains ~32 GB of attention
    intermediates).
  - optimize=False by default: on torch 2.15 builds the ONNX optimizer can
    silently DROP the `+ 1e-12` in every RMSNorm -> the graph computes
    x*Reciprocal(Sqrt(Mean(x^2))) and produces NaN on zero-padded chunk
    tails. The post-export audit below fails loudly if any Sqrt is still
    fed directly by a ReduceMean. (Newer 2.15 builds keep the eps as a
    shared Constant — the audit accepts both patched forms.)
  - The published 6-stem artifact (709,285,114 B, sha256 in the HF repo's
    SHA256SUMS) is the OPTIMIZED graph + the 111-site post-export eps
    patch (Add(mean, 1e-12) before each norm Sqrt). Re-exporting here with
    the default optimize=False produces a mathematically identical,
    slightly larger, unoptimized graph — verify parity before use.

Usage:
  python export/to_onnx.py --ckpt BS-Rofo-SW-Fixed.ckpt \
      --yaml BS-Rofo-SW-Fixed.yaml --out bs_roformer_sw6.onnx
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BSRoformerSW  # noqa: E402

T = 1151  # frame count per 588800-sample chunk
OPSET = 17  # torch 2.15 dynamo implements 18; down-conversion unsupported
IN_NAME = "stft_chunk"
OUT_NAME = "masks"
EXPECTED_PARAMS = 174_656_500


def eps_audit(model) -> dict:
    """Classify every Sqrt node by its input producer.

    The T6 bug signature is a norm Sqrt fed DIRECTLY by ReduceMean (eps
    dropped). Both healthy forms are accepted:
      - Sqrt(Add(mean, 1e-12))   (post-export patch / optimize=False)
      - Sqrt fed via a Constant eps (newer exporter builds)
    Sqrts unrelated to norms (other math) are reported, not failed.
    """
    by_out: dict[str, object] = {}
    for n in model.graph.node:
        for o in n.output:
            by_out[o] = n
    init_names = {i.name for i in model.graph.initializer}
    cnt = {"patched_add": 0, "via_constant": 0, "unpatched_reduce_mean": 0, "other": 0}
    for n in model.graph.node:
        if n.op_type != "Sqrt" or not n.input:
            continue
        p = by_out.get(n.input[0])
        if p is None:  # graph input / initializer
            cnt["via_constant"] += 1
        elif p.op_type == "Add" and len(p.input) == 2 and (
            p.input[1] in init_names or by_out.get(p.input[1]) is not None
        ):
            cnt["patched_add"] += 1
        elif p.op_type == "Constant":
            cnt["via_constant"] += 1
        elif p.op_type == "ReduceMean":
            cnt["unpatched_reduce_mean"] += 1
        else:
            cnt["other"] += 1
    return cnt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="BS-Rofo-SW-Fixed.ckpt")
    ap.add_argument("--yaml", type=Path, required=True, help="BS-Rofo-SW-Fixed.yaml")
    ap.add_argument("--out", type=Path, required=True, help="output .onnx path")
    ap.add_argument("--optimize", action="store_true",
                    help="use the exporter's graph optimizer (requires the "
                         "111-site eps patch afterwards — see header)")
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_start = time.time()
    print(f"torch {torch.__version__} | onnx {onnx.__version__} | "
          f"onnxruntime {ort.__version__}", flush=True)

    t0 = time.time()
    model = BSRoformerSW.from_yaml(str(args.yaml))
    print(f"model built from yaml in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    sd = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
    # strict=True raises on any missing/unexpected key (reference: 1939 keys, 0/0)
    model.load_state_dict(sd, strict=True)
    del sd  # peak-RAM guard
    gc.collect()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAMS, (n_params, EXPECTED_PARAMS)
    print(f"ckpt loaded strict: {n_params:,} params ({time.time() - t0:.1f}s)", flush=True)

    x = torch.randn(4100, T, dtype=torch.float32)
    t0 = time.time()
    wlist = []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        wlist = wl
        torch.onnx.export(
            model,
            (x,),
            str(args.out),
            input_names=[IN_NAME],
            output_names=[OUT_NAME],
            opset_version=OPSET,
            dynamo=True,
            optimize=args.optimize,
        )
    export_s = time.time() - t0
    print(f"torch.onnx.export wall: {export_s:.1f}s (optimize={args.optimize})", flush=True)
    for w in wlist:
        print(f"  warning: {w.category.__name__}: {str(w.message)[:200]}", flush=True)

    m = onnx.load(str(args.out))
    nodes = list(m.graph.node)
    opsets = sorted({(int(o.version), o.domain or "ai.onnx") for o in m.opset_import})
    print(f"graph: node_count={len(nodes)}, opset_import={opsets}, "
          f"size={args.out.stat().st_size:,} B", flush=True)
    print("top ops: " + ", ".join(f"{k}:{v}" for k, v in Counter(n.op_type for n in nodes).most_common(10)),
          flush=True)

    onnx.checker.check_model(m, full_check=True)
    print("onnx.checker: PASS (full_check=True)", flush=True)

    eps = eps_audit(m)
    print(f"eps audit: {eps}", flush=True)
    assert eps["unpatched_reduce_mean"] == 0, (
        "RMSNorm eps DROPPED (Sqrt fed directly by ReduceMean) — the graph will "
        "produce NaN on zero-padded chunk tails. Re-export with optimize=False "
        "or apply the 111-site post-export eps patch."
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(args.out), so)
    for i in sess.get_inputs():
        print(f"  input  name={i.name!r} shape={i.shape} type={i.type}", flush=True)
    for o in sess.get_outputs():
        print(f"  output name={o.name!r} shape={o.shape} type={o.type}", flush=True)
    assert sess.get_outputs()[0].shape[1] == 6

    print(f"total wall: {time.time() - t_start:.1f}s", flush=True)
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
