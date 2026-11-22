"""Build V3c (bs_roformer_sw6_vocals_int8dyn_pc.onnx): per-channel dynamic
int8 vocals-only mask graph from the V1 fp32 graph.

Transform: (1) fold every MatMul/Gemm whose B input is a Transpose of a 2-D
f32 initializer into a pre-transposed "<w>_tp" initializer — transpose is
pure layout (no arithmetic), so bit-identity is asserted per slot; (2)
quantize the folded graph with onnxruntime.quantization.quantize_dynamic,
per_channel=True (published-artifact config: op types MatMul+Gemm, QInt8
weights, IntegerOps dynamic format — DynamicQuantizeLinear + MatMulInteger
+ Cast, QUInt8 activations fixed by dynamic mode).

Invariants enforced (each raises SystemExit; no further artifact writes
after a failure): per-slot fold bit-identity (serialize round-trip and
inverse-perm round-trip vs the original), fold initializer name collision,
safe Transpose removal (only when its output has no other consumer), zero
leftover const-Transpose B slots, quantize_dynamic exposes per_channel and
weight_type, ORT InferenceSession load (no run), onnx checker full_check
on the output, output size window, op census (DynamicQuantizeLinear > 0,
MatMulInteger > 0, QuantizeLinear == 0, DequantizeLinear == 0, int8 2-D
initializer count == MatMulInteger count), per-channel weight scales
(f32 "<weight>_scale": all 1-D vectors, zero scalar, count == int8 weight
count).

Usage:
  python export/to_vocals_int8dyn_pc.py --v1 bs_roformer_sw6_vocals.onnx \
      --out bs_roformer_sw6_vocals_int8dyn_pc.onnx \
      [--size-window-mb MIN MAX]    # default 50 70; 0 0 disables
"""

from __future__ import annotations

import argparse
import inspect
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

DEFAULT_SIZE_WINDOW_MB = (50.0, 70.0)  # tolerance around the expected ~55-60 MB

# Published-artifact config — do not change without re-verifying.
QUANT_CONFIG = {
    "op_types_to_quantize": ["MatMul", "Gemm"],
    "weight_type": QuantType.QInt8,  # int8, symmetric
    "reduce_range": False,
    "use_external_data_format": False,
    "extra_options": {"MatMulConstBOnly": True},
}


def fail(msg: str) -> None:
    raise SystemExit(f"FATAL: {msg}")


def init_bytes(t) -> int:
    n = 1
    for d in t.dims:
        n *= int(d)
    return n * 4  # f32 only, by construction


def check_ort_support() -> None:
    """Fail loudly at build start if this ORT build cannot do per_channel (needed by V3c)."""
    params = inspect.signature(quantize_dynamic).parameters
    if "per_channel" not in params:
        fail(
            f"ORT {ort.__version__} quantize_dynamic has no 'per_channel' argument "
            f"(signature: {list(params)}). V3c requires per_channel=True. Refusing to build."
        )
    if "weight_type" not in params:
        fail(f"ORT {ort.__version__} quantize_dynamic has no 'weight_type' argument: {list(params)}")


def fold_const_transpose(model) -> tuple[int, int, int, float]:
    """Rewire every MatMul/Gemm B = Transpose(f32 const) to B = transposed const.

    Returns (n_folded, n_skipped, n_transpose_removed, mb_folded).
    """
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    node_by_out: dict[str, onnx.NodeProto] = {}
    for n in g.node:
        for o in n.output:
            node_by_out[o] = n
    # count consumers of every tensor name (for safe Transpose-node removal)
    consumers = Counter(inp for n in g.node for inp in n.input)

    folded = 0
    skipped = 0
    mb_folded = 0.0
    to_remove: list[onnx.NodeProto] = []

    for n in list(g.node):
        if n.op_type not in ("MatMul", "Gemm") or len(n.input) < 2:
            continue
        b = n.input[1]
        if b in inits:
            continue  # already a const-B slot
        prod = node_by_out.get(b)
        if prod is None or prod.op_type != "Transpose":
            continue
        wname = prod.input[0]
        if wname not in inits:
            skipped += 1
            continue
        w = inits[wname]
        if w.data_type != onnx.TensorProto.FLOAT:
            skipped += 1
            continue
        perm = None
        for a in prod.attribute:
            if a.name == "perm":
                perm = list(a.ints)
        arr = numpy_helper.to_array(w)
        if perm is None:
            new_arr = np.ascontiguousarray(np.transpose(arr))  # full axis reversal (.T for 2-D)
            inv_perm = None
        else:
            new_arr = np.ascontiguousarray(np.transpose(arr, perm))
            inv_perm = [int(i) for i in np.argsort(perm)]
        new_name = wname + "_tp"
        if new_name in inits:
            fail(f"initializer name collision: {new_name}")
        new_t = numpy_helper.from_array(new_arr, new_name)
        # PER-SLOT BIT-IDENTITY ASSERTS (transpose = pure layout, no arithmetic)
        rt = numpy_helper.to_array(new_t)
        if not np.array_equal(rt, new_arr, equal_nan=True):
            fail(f"bit-identity FAIL (serialize round-trip) for {new_name}")
        back = np.transpose(rt) if inv_perm is None else np.transpose(rt, inv_perm)
        if not np.array_equal(np.ascontiguousarray(back), arr, equal_nan=True):
            fail(f"bit-identity FAIL (round-trip vs original) for {new_name}")
        n.input[1] = new_name
        g.initializer.append(new_t)
        inits[new_name] = new_t
        # safe removal: Transpose output consumed only by this B slot
        if consumers[b] <= 1:
            to_remove.append(prod)
        folded += 1
        mb_folded += init_bytes(w) / 1e6

    for prod in to_remove:
        g.node.remove(prod)

    # verify: no const-Transpose B slots remain
    node_by_out2 = {o: n for n in g.node for o in n.output}
    leftovers = []
    for n in g.node:
        if n.op_type not in ("MatMul", "Gemm") or len(n.input) < 2:
            continue
        p = node_by_out2.get(n.input[1])
        if p is not None and p.op_type == "Transpose" and p.input[0] in inits:
            leftovers.append(n.name)
    if leftovers:
        fail(f"const-Transpose B slots remain after fold: {leftovers}")

    return folded, skipped, len(to_remove), mb_folded


def light_checks(dst: Path, size_window_mb: tuple[float, float]) -> None:
    """Built-in light checks on the built artifact; each fails loudly. No runs."""
    # 1) ORT InferenceSession load (no run)
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 14
        opts.enable_cpu_mem_arena = False
        sess = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
        ins = [i.name for i in sess.get_inputs()]
        outs = [o.name for o in sess.get_outputs()]
    except Exception as e:  # noqa: BLE001
        fail(f"ORT InferenceSession load failed: {e}")
    print(f"check ort_load: PASS (no run); inputs={ins}; outputs={outs}", flush=True)

    m = onnx.load(str(dst), load_external_data=False)

    # 2) onnx checker full_check on the output
    try:
        onnx.checker.check_model(m, full_check=True)
    except Exception as e:  # noqa: BLE001
        fail(f"onnx.checker full_check failed: {e}")
    print("check onnx.checker(full_check=True): PASS", flush=True)

    # 3) file size window
    size_mb = dst.stat().st_size / 1e6
    lo, hi = size_window_mb
    if lo == 0.0 and hi == 0.0:
        print(f"check size: {size_mb:.2f} MB (size check disabled)", flush=True)
    elif not lo <= size_mb <= hi:
        fail(f"output size {size_mb:.2f} MB outside window [{lo:.0f}, {hi:.0f}] MB")
    else:
        print(f"check size: {size_mb:.2f} MB in [{lo:.0f}, {hi:.0f}] MB", flush=True)

    # 4) op census (IntegerOps dynamic format + int8 weights)
    g = m.graph
    ops = Counter(n.op_type for n in g.node)
    int8_weights = [t for t in g.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    n_dql = ops.get("DynamicQuantizeLinear", 0)
    n_mmin = ops.get("MatMulInteger", 0)
    n_ql = ops.get("QuantizeLinear", 0)
    n_dq = ops.get("DequantizeLinear", 0)
    n_gemm32 = ops.get("Gemm", 0)
    n_mm32 = ops.get("MatMul", 0)
    # IntegerOps dynamic format: >0 DQL + MatMulInteger, exactly 0 Q/DQ,
    # and one int8 2-D weight per MatMulInteger.
    problems = []
    if n_dql == 0:
        problems.append("no DynamicQuantizeLinear nodes")
    if n_mmin == 0:
        problems.append("no MatMulInteger nodes (quantization did not take)")
    if n_ql != 0 or n_dq != 0:
        problems.append(f"unexpected QuantizeLinear={n_ql}/DequantizeLinear={n_dq} in dynamic IntegerOps format")
    if len(int8_weights) != n_mmin:
        problems.append(f"int8 2-D weights ({len(int8_weights)}) != MatMulInteger count ({n_mmin})")
    if problems:
        fail("op census FAIL: " + "; ".join(problems))
    print(f"check op census: PASS (DynamicQuantizeLinear={n_dql}, MatMulInteger={n_mmin}, "
          f"QuantizeLinear={n_ql}, DequantizeLinear={n_dq}, int8_2d_weights={len(int8_weights)}, "
          f"residual_f32 Gemm={n_gemm32} MatMul={n_mm32})", flush=True)

    # 5) weight scale initializers (f32, name suffix "_scale"): per-channel
    # build -> all 1-D vectors, zero scalar, count == int8 weight count.
    scales = [t for t in g.initializer if t.data_type == onnx.TensorProto.FLOAT and t.name.endswith("_scale")]
    n_scalar = sum(1 for t in scales if len(t.dims) == 0)
    n_vec = sum(1 for t in scales if len(t.dims) == 1)
    n_bad = len(scales) - n_scalar - n_vec
    problems = []
    if not scales:
        problems.append("no weight scale initializers found")
    if n_bad:
        problems.append(f"{n_bad} scale initializers are neither 0-D nor 1-D")
    if n_scalar:
        problems.append(f"{n_scalar} scalar (per-tensor) scale initializers; per-channel build must have 0")
    if len(scales) != len(int8_weights):
        problems.append(f"scale count ({len(scales)}) != int8 weight count ({len(int8_weights)})")
    if not n_vec:
        problems.append("no 1-D (per-channel) scale initializers")
    if problems:
        fail("weight scale check FAIL: " + "; ".join(problems))
    print(f"check weight scales: PASS ({n_vec} per-channel 1-D vectors, 0 scalar; "
          f"count == int8 weight count == {len(int8_weights)})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", type=Path, required=True,
                    help="V1 fp32 vocals ONNX (bs_roformer_sw6_vocals.onnx)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output .onnx path (bs_roformer_sw6_vocals_int8dyn_pc.onnx)")
    ap.add_argument("--size-window-mb", type=float, nargs=2, default=list(DEFAULT_SIZE_WINDOW_MB),
                    metavar=("MIN", "MAX"),
                    help="output size check window in MB (default: 50 70); 0 0 disables")
    args = ap.parse_args()

    check_ort_support()

    if not args.v1.is_file():
        fail(f"V1 not found: {args.v1}")
    print(f"loading V1: {args.v1}", flush=True)
    model = onnx.load(str(args.v1))  # .onnx.data sibling inlined into memory

    n_folded, n_skipped, n_removed, mb_folded = fold_const_transpose(model)
    print(f"folded {n_folded} const-Transpose B slots ({mb_folded:.2f} MB); "
          f"skipped {n_skipped}; removed {n_removed} Transpose nodes", flush=True)

    tmpdir = Path(tempfile.mkdtemp(prefix="vocals_int8dyn_pc_"))
    try:
        pre = tmpdir / "v1_folded.onnx"
        onnx.save(model, str(pre))
        print(f"folded graph -> {pre} ({pre.stat().st_size:,} B, temp)", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            str(pre),
            str(args.out),
            op_types_to_quantize=list(QUANT_CONFIG["op_types_to_quantize"]),
            per_channel=True,  # V3c fixed
            reduce_range=QUANT_CONFIG["reduce_range"],
            weight_type=QUANT_CONFIG["weight_type"],
            use_external_data_format=QUANT_CONFIG["use_external_data_format"],
            extra_options=dict(QUANT_CONFIG["extra_options"]),
        )
        print(f"quantize_dynamic (per_channel=True) -> {args.out} ({args.out.stat().st_size:,} B)", flush=True)
        light_checks(args.out, tuple(args.size_window_mb))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
