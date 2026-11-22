"""Build the V2 weights-only int8 vocals artifact (bs_roformer_sw6_vocals_int8wo_b32.onnx).

Transform: V1 (fp32 one-stem vocals graph, the export/to_vocals_fp32.py
output) -> V2, holding the production CLI's exact block-32 q8_0 weights,
dequantized to f32 at runtime. For every linear-weight initializer that
maps to a GGUF q8_0 tensor:
  (a) it is replaced in place by an INT8 initializer holding the raw q
      values (file block order, ckpt (out, in) layout);
  (b) an f32 scale initializer f32(f16 delta) of shape (out, in/32) is
      added;
  (c) a DQ chain feeding every consumer is wired in:
      Reshape (out,in) -> (out,in/32,32) -> Cast f32 -> Mul scale
      (out,in/32,1) -> Reshape (out,in), plus one Transpose when the
      consumer stores the weight transposed.
All other initializers stay f32. The DQ uses plain core ops, not
DequantizeLinear: ORT's CPU kernel rejects 2-D block-scale scales.

Guards (each a SystemExit; the output is never written after a failure):
GGUF little-endian + tensor counts (881 q8_0 + 1058 f32 + 3 buffer_* i32);
name-map injectivity; weight-slot census (2-D f32 initializer, directly or
via Transpose(perm (1,0))); vocals stem-remap auto-detection; every slot
maps to a q8_0 or f32 GGUF tensor by name (named V1 weights required); no
duplicate GGUF claims; per-slot V1-vs-GGUF sync within 1% of amplitude;
in_dim % 32 == 0; post-rewrite census (Gemm/MatMul counts unchanged, int8
initializer count == converted, DQ Mul count == converted, eps-site count
unchanged at 111, every converted B fed by its DQ chain); onnx.checker
full_check; ORT session load.

Usage:
  python export/to_vocals_int8wo.py --v1 bs_roformer_sw6_vocals.onnx \
      --gguf BS-RoFormer-SW-6stem-q8_0.gguf \
      --out bs_roformer_sw6_vocals_int8wo_b32.onnx
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import gguf
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

Q8_0 = gguf.GGMLQuantizationType.Q8_0
F32 = gguf.GGMLQuantizationType.F32

EXPECTED_Q8_0 = 881
EXPECTED_F32 = 1058
EXPECTED_I32 = 3  # buffer_* band buffers, not model weights

EXPECTED_EPS_SITES = 111  # 62 band-split + 24 block sub-layers + 1 final norm
VOCALS_STEM = 3  # ckpt stem order 0..5 = bass, drums, other, vocals, guitar, piano
SYNC_REL_THRESHOLD = 0.01  # per-slot V1-vs-GGUF sync: max|diff| <= 1% of amplitude


def gguf_open(path: Path):
    """Open the GGUF; fail loudly unless it is little-endian and holds
    exactly 881 q8_0 + 1058 f32 tensors (plus the 3 buffer_* i32 band
    buffers)."""
    if not path.exists():
        raise FileNotFoundError(f"GGUF not found: {path}")
    reader = gguf.GGUFReader(str(path))
    if reader.byte_order != "I":
        raise SystemExit(f"STOP: big-endian GGUF not supported (byte_order={reader.byte_order})")
    counts = {"q8_0": 0, "f32": 0, "other": []}
    for t in reader.tensors:
        if t.tensor_type is Q8_0:
            counts["q8_0"] += 1
        elif t.tensor_type is F32:
            counts["f32"] += 1
        else:
            counts["other"].append((t.name, int(t.tensor_type), [int(x) for x in t.shape]))
    if counts["q8_0"] != EXPECTED_Q8_0 or counts["f32"] != EXPECTED_F32:
        raise SystemExit(
            f"STOP: unexpected GGUF tensor counts: q8_0={counts['q8_0']} (expected {EXPECTED_Q8_0}), "
            f"f32={counts['f32']} (expected {EXPECTED_F32}); other={counts['other']}"
        )
    if len(counts["other"]) != EXPECTED_I32 or any(
        not name.startswith("buffer_") for name, _, _ in counts["other"]
    ):
        raise SystemExit(f"STOP: unexpected non-q8_0/f32 tensors: {counts['other']}")
    return reader, {"q8_0": counts["q8_0"], "f32": counts["f32"], "buffers": len(counts["other"])}


# map_key_name: byte-for-byte copy of the function from the BSRoformer.cpp
# converter (scripts/convert_to_gguf.py, MIT). Do not alter.
def map_key_name(key: str) -> str:
    """
    Map PyTorch state_dict keys to GGUF format (blk.{bid}.*).
    Standardizes suffixes: gamma -> weight, beta -> bias.
    """

    def standardize_suffix(param_name: str) -> str:
        if param_name == "gamma":
            return "weight"
        if param_name == "beta":
            return "bias"
        return param_name

    parts = key.split(".")
    suffix = standardize_suffix(parts[-1])

    # Transformer Layers
    if key.startswith("layers."):
        layer_idx = parts[1]
        tf_idx = parts[2]  # 0=Time, 1=Freq
        type_str = "time" if tf_idx == "0" else "freq"

        # Final Norm: layers.0.0.norm.gamma
        if len(parts) >= 5 and parts[3] == "norm":
            return f"blk.{layer_idx}.{type_str}_norm.{suffix}"

        # Sub-layers (Attention=0, FF=1)
        if len(parts) >= 6 and parts[3] == "layers":
            block_sub_idx = parts[5]

            if block_sub_idx == "0":  # Attention
                if len(parts) > 6:
                    sub_name = parts[6]
                    if sub_name == "norm":
                        return f"blk.{layer_idx}.{type_str}_attn_norm.{suffix}"
                    if sub_name == "to_qkv":
                        return f"blk.{layer_idx}.{type_str}_attn_qkv.{suffix}"
                    if sub_name == "to_out":
                        return f"blk.{layer_idx}.{type_str}_attn_out.{suffix}"
                    if sub_name == "to_gates":
                        return f"blk.{layer_idx}.{type_str}_attn_gate.{suffix}"

            elif block_sub_idx == "1":  # FeedForward
                if len(parts) >= 8 and parts[6] == "net":
                    net_idx = parts[7]
                    if net_idx == "0":
                        return f"blk.{layer_idx}.{type_str}_ff_norm.{suffix}"
                    if net_idx == "1":
                        return f"blk.{layer_idx}.{type_str}_ff_in.{suffix}"
                    if net_idx == "4":
                        return f"blk.{layer_idx}.{type_str}_ff_out.{suffix}"

    # BandSplit
    if key.startswith("band_split.to_features"):
        band_idx = parts[2]
        layer_idx = parts[3]  # 0=Norm, 1=Linear

        if layer_idx == "0":
            return f"band_split.{band_idx}.norm.{suffix}"
        if layer_idx == "1":
            return f"band_split.{band_idx}.linear.{suffix}"

    # Mask Estimator
    if key.startswith("mask_estimators"):
        est_idx = parts[1]
        freq_idx = parts[3]
        layer_idx = parts[5]  # 0, 2, 4
        return f"mask_est.{est_idx}.freq.{freq_idx}.mlp.{layer_idx}.{suffix}"

    # Final Norm
    if key.startswith("final_norm"):
        return f"final_norm.{suffix}"

    return key.replace(".", "_")


def invert_name_map(ckpt_keys) -> dict:
    """ckpt keys -> GGUF names (map_key_name) inverted to GGUF name -> ckpt
    key. Collisions (non-injective map) fail loudly."""
    gguf_to_ckpt: dict[str, str] = {}
    for k in ckpt_keys:
        g = map_key_name(k)
        if g in gguf_to_ckpt:
            raise SystemExit(f"STOP: map_key_name not injective: {k} and {gguf_to_ckpt[g]} -> {g}")
        gguf_to_ckpt[g] = k
    return gguf_to_ckpt


def _dequant_q8_0_flat(raw_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw q8_0 bytes (len multiple of 34) -> (q int8 (N,32), delta f32 (N,))
    in file block order. 34 B block = f16 delta (little-endian) + 32 x int8;
    value = delta * q. Explicit little-endian view (the file is declared
    little-endian; big-endian is rejected in gguf_open)."""
    n = raw_u8.size // 34
    # Copy to a fresh contiguous array: reader.data is a read-only memmap and
    # the block rows are non-contiguous in it.
    blocks = np.ascontiguousarray(raw_u8[: n * 34].reshape(n, 34))
    delta = blocks[:, :2].view("<f2").astype(np.float32).ravel()
    q = blocks[:, 2:].view(np.int8)
    return q, delta


class GGUFDequantizer:
    """Dequant access to the q8_0 GGUF, keyed by GGUF tensor name."""

    def __init__(self, reader):
        self.reader = reader
        self.tensors = {t.name: t for t in reader.tensors}

    # -- lookups -----------------------------------------------------------
    def is_q8_0(self, name: str) -> bool:
        t = self.tensors.get(name)
        return t is not None and t.tensor_type is Q8_0

    def is_f32(self, name: str) -> bool:
        t = self.tensors.get(name)
        return t is not None and t.tensor_type is F32

    def shape_ckpt(self, name: str) -> tuple:
        """ckpt (model parameter) shape: 2-D GGUF (in,out) -> (out,in); 1-D identity."""
        gshape = [int(x) for x in self.tensors[name].shape]
        return tuple(reversed(gshape)) if len(gshape) == 2 else tuple(gshape)

    # -- raw blocks / dequant ----------------------------------------------
    def _raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return np.ascontiguousarray(self.reader.data[t.data_offset : t.data_offset + t.n_bytes])

    def q_block(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """q8_0 tensor -> (q int8 (N,32) in file block order,
        delta f32 (N,) = f32(f16 delta), file block order)."""
        if not self.is_q8_0(name):
            raise SystemExit(f"STOP: {name} is not a q8_0 tensor in the GGUF")
        return _dequant_q8_0_flat(self._raw(name).view(np.uint8))

    def dequant(self, name: str) -> np.ndarray:
        """q8_0 tensor -> f32 (out, in) in ckpt row-major layout (the flat
        file order IS the ckpt row-major order)."""
        if not self.is_q8_0(name):
            raise SystemExit(f"STOP: {name} is not a q8_0 tensor in the GGUF")
        q, delta = self.q_block(name)
        flat = (q.astype(np.float32) * delta[:, None]).ravel()
        return flat.reshape(self.shape_ckpt(name))

    def dequant_f32(self, name: str) -> np.ndarray:
        """f32 tensor -> f32 array in ckpt layout (2-D: (out,in); 1-D identity)."""
        if not self.is_f32(name):
            raise SystemExit(f"STOP: {name} is not an f32 tensor in the GGUF")
        t = self.tensors[name]
        arr = self._raw(name).view("<f4")
        return arr.reshape(self.shape_ckpt(name)).copy()


def count_eps_sites(g) -> int:
    """FORM-AGNOSTIC RMSNorm eps-site counter: a site counts iff
    Sqrt <- Add(X, C) where one Add input traces to a ReduceMean and the
    other is an initializer or a Constant-node output holding an f32 value
    ~= 1e-12 (the value is verified, not just its presence). V1 may carry
    the eps patch as per-site initializers or as one shared Constant node
    feeding all the Adds; both forms are valid and both are counted."""
    inits = {i.name: i for i in g.initializer}
    node_by_out = {}
    const_val = {}
    for n in g.node:
        for o in n.output:
            if o:
                node_by_out[o] = n
        if n.op_type == "Constant" and n.output:
            try:
                const_val[n.output[0]] = numpy_helper.to_array(n.attribute[0].t).ravel()
            except Exception:
                pass

    def is_eps_const(name: str) -> bool:
        if name in inits:
            v = numpy_helper.to_array(inits[name]).ravel()
            return bool(np.any(np.abs(v - 1e-12) < 1e-15))
        src = node_by_out.get(name)
        if src is not None and src.op_type == "Constant":
            v = const_val.get(name)
            return v is not None and bool(np.abs(v - 1e-12) < 1e-15)
        return False

    count = 0
    for n in g.node:
        if n.op_type != "Sqrt":
            continue
        add = node_by_out.get(n.input[0])
        if add is None or add.op_type != "Add" or len(add.input) != 2:
            continue
        x, c = add.input
        if (node_by_out.get(x) is not None and node_by_out[x].op_type == "ReduceMean"
                and is_eps_const(c)) or \
           (node_by_out.get(c) is not None and node_by_out[c].op_type == "ReduceMean"
            and is_eps_const(x)):
            count += 1
    return count


def linear_weight_slots(g, inits: dict):
    """(slots, activation_b, via_transpose): slots = [(node, init_name,
    init_shape)] for every Gemm/MatMul whose B input is a 2-D f32
    initializer — directly, OR via a Transpose(perm (1,0)) node:
      MatMul(X, Transpose(W)), W a 2-D f32 initializer in ckpt (out,in)
      layout. V1's transformer linears are stored this way and keep the
      ckpt-style initializer names.
    activation_b = the set of B names that are activations (the attention
    score MatMuls, untouched); via_transpose = the slot initializer names
    whose node is fed through the surviving graph Transpose (its output
    feeds the node; the Transpose's input is rewired to the DQ chain)."""
    slots, activation_b, via_transpose = [], set(), set()
    node_by_out = {}
    for n in g.node:
        for o in n.output:
            if o:
                node_by_out[o] = n
    for n in g.node:
        if n.op_type not in ("Gemm", "MatMul") or len(n.input) < 2:
            continue
        b = n.input[1]
        if b in inits:
            init = inits[b]
            if init.data_type != TensorProto.FLOAT or len(init.dims) != 2:
                raise SystemExit(f"STOP: {n.op_type} {n.name}: B '{b}' is a 2-D "
                                 f"initializer of dtype {init.data_type}, expected f32")
            slots.append((n, b, [int(d) for d in init.dims]))
            continue
        producer = node_by_out.get(b)
        if (producer is not None and producer.op_type == "Transpose"
                and producer.input[0] in inits):
            init = inits[producer.input[0]]
            if init.data_type != TensorProto.FLOAT or len(init.dims) != 2:
                raise SystemExit(f"STOP: {n.op_type} {n.name}: B '{b}' is a "
                                 f"Transpose of a 2-D initializer of dtype "
                                 f"{init.data_type}, expected f32")
            perm = (list(producer.attribute[0].ints) if producer.attribute
                    else [1, 0])
            if perm != [1, 0]:
                raise SystemExit(f"STOP: {n.op_type} {n.name}: B '{b}' Transpose "
                                 f"perm {perm} != (1,0); not a weight slot")
            w = producer.input[0]
            slots.append((n, w, [int(d) for d in init.dims]))
            via_transpose.add(w)
            continue
        activation_b.add(b)  # attention score MatMuls: B is a computed activation
    return slots, activation_b, via_transpose


def ckpt_shape_from_gguf(gguf_deq: GGUFDequantizer, gname: str) -> tuple:
    """(out, in) logical linear shape of a 2-D GGUF weight (ckpt layout)."""
    shp = gguf_deq.shape_ckpt(gname)
    if len(shp) != 2:
        raise SystemExit(f"STOP: GGUF tensor {gname} is not 2-D (shape {shp})")
    return shp


def build_dq_chain(b: str, out_dim: int, in_dim: int, consumer_layout: tuple,
                   ckpt_layout: tuple):
    """Block-32 DQ: int8 (file order, ckpt layout) + f32 scale (out, in/32)
    -> f32 in the slot's consumer layout. Returns (nodes, shape_inits,
    scale_name, dq_out_name)."""
    if in_dim % 32 != 0:
        raise SystemExit(f"STOP: {b}: in-dim {in_dim} not a multiple of 32")
    need_transpose = tuple(consumer_layout) != tuple(ckpt_layout)
    b32 = in_dim // 32
    q_out, s_out, dq_out = f"{b}_v2_q", f"{b}_v2_scale", f"{b}_v2_dq"
    r3_out = dq_out if not need_transpose else f"{b}_v2_oi"  # chain's final output
    nodes = [
        helper.make_node("Reshape", [b, f"{b}_v2_r1_shape"], [q_out], name=f"dq_{b}_r1"),
        helper.make_node("Cast", [q_out], [f"{b}_v2_f32"], to=TensorProto.FLOAT, name=f"dq_{b}_cast"),
        helper.make_node("Reshape", [s_out, f"{b}_v2_r2_shape"], [f"{b}_v2_s1"], name=f"dq_{b}_r2"),
        helper.make_node("Mul", [f"{b}_v2_f32", f"{b}_v2_s1"], [f"{b}_v2_mul"], name=f"dq_{b}_mul"),
        helper.make_node("Reshape", [f"{b}_v2_mul", f"{b}_v2_r3_shape"], [r3_out], name=f"dq_{b}_r3"),
    ]
    shape_inits = [
        numpy_helper.from_array(np.array([out_dim, b32, 32], dtype=np.int64), f"{b}_v2_r1_shape"),
        numpy_helper.from_array(np.array([out_dim, b32, 1], dtype=np.int64), f"{b}_v2_r2_shape"),
        numpy_helper.from_array(np.array([out_dim, in_dim], dtype=np.int64), f"{b}_v2_r3_shape"),
    ]
    if need_transpose:
        nodes.append(helper.make_node("Transpose", [r3_out], [dq_out], perm=[1, 0], name=f"dq_{b}_tr"))
    return nodes, shape_inits, s_out, dq_out


def build_v2(v1_path: Path, gguf_path: Path, out_path: Path) -> None:
    model = onnx.load(str(v1_path))
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    ops_before = Counter(n.op_type for n in g.node)

    # -- GGUF side ------------------------------------------------------------
    reader, counts = gguf_open(gguf_path)
    gguf_deq = GGUFDequantizer(reader)
    gguf_types = {t.name: t.tensor_type for t in reader.tensors}
    print(f"GGUF: q8_0={counts['q8_0']}, f32={counts['f32']}; ONNX {v1_path.name}: "
          f"{len(g.node)} nodes, {len(inits)} initializers", flush=True)

    eps_before = count_eps_sites(g)
    if eps_before != EXPECTED_EPS_SITES:
        raise SystemExit(f"STOP: eps sites before={eps_before} (expected {EXPECTED_EPS_SITES})")

    # -- pass 1: slot census + mapping plan ------------------------------------
    slots, activation_b, via_transpose = linear_weight_slots(g, inits)
    # V1's mask heads carry stem index 0 but hold ckpt stem 3's values (the
    # vocals stem was remapped to 0 for the one-stem export) -> the GGUF name
    # must be looked up under the ckpt-side stem index. Auto-detected from the
    # head indices present in the initializer names.
    mask_stem_ids = {int(i.name.split(".")[1]) for i in g.initializer
                     if i.name.startswith("mask_estimators.")}
    if mask_stem_ids == {0}:
        vocals_remap = True
    elif not mask_stem_ids or mask_stem_ids == set(range(6)):
        vocals_remap = False
    else:
        raise SystemExit(f"STOP: unexpected mask head stem indices {sorted(mask_stem_ids)}")

    def ckpt_key(b: str) -> str:
        if vocals_remap and b.startswith("mask_estimators.0."):
            return f"mask_estimators.{VOCALS_STEM}." + b.split(".", 2)[2]
        return b

    # name-map injectivity over the (remapped) initializer key space
    gguf_to_ckpt = invert_name_map({ckpt_key(i.name) for i in g.initializer})
    print(f"name map: injective over {len(gguf_to_ckpt)} GGUF names", flush=True)

    plan = []          # (node, init_name, gname, ckpt_layout, consumer_layout)
    f32_kept = []      # linear weights the GGUF itself keeps f32
    holes = []         # slots whose (remapped) name maps to no GGUF tensor
    claimed: set[str] = set()
    for node, b, wshape in slots:
        gname = map_key_name(ckpt_key(b))
        ttype = gguf_types.get(gname)
        if ttype is Q8_0:
            ckpt_layout = ckpt_shape_from_gguf(gguf_deq, gname)
            if tuple(wshape) not in (ckpt_layout, ckpt_layout[::-1]):
                raise SystemExit(f"STOP: {node.op_type} {node.name}: weight '{b}' shape "
                                  f"{wshape} matches neither ckpt layout {ckpt_layout} "
                                  f"nor its transpose")
            if gname in claimed:
                raise SystemExit(f"STOP: two initializers map to GGUF tensor {gname}")
            claimed.add(gname)
            plan.append((node, b, gname, ckpt_layout, tuple(wshape)))
        elif ttype is F32:
            f32_kept.append(b)
        else:
            # weights are mapped by name only (V1 keeps the ckpt names):
            # any unmapped slot, Gemm or MatMul, is a hard failure
            holes.append((b, node.op_type, node.name))
    if holes:
        raise SystemExit(f"STOP: {len(holes)} linear weights map to no GGUF tensor "
                         f"(mapping hole); the V2 builder requires named V1 weights: "
                         f"{holes[:8]}")

    n_tr = sum(1 for p in plan if p[1] in via_transpose)
    if n_tr != len(via_transpose):
        raise SystemExit(f"STOP: via_transpose slots {len(via_transpose)} "
                         f"but {n_tr} landed in the int8 plan")
    if len({p[1] for p in plan}) != len(plan):
        raise SystemExit("STOP: two GEMMs share a weight initializer")
    if len({p[2] for p in plan}) != len(plan):
        raise SystemExit("STOP: two weight initializers map to the same GGUF tensor")
    print(f"weight slots: {len(slots)} total = {len(plan)} -> int8 "
          f"+ {len(f32_kept)} kept f32; activation-B MatMuls untouched: {len(activation_b)}",
          flush=True)

    # -- pass 2: rewrite --------------------------------------------------------
    consumers: dict[str, list] = {}
    for n in g.node:
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)

    new_inits = []
    insertions = []  # (earliest_consumer, chain_nodes)
    for node, b, gname, ckpt_layout, consumer_layout in plan:
        out_dim, in_dim = ckpt_layout
        q, delta = gguf_deq.q_block(gname)
        q_oi = q.reshape(out_dim, in_dim)  # file block order IS ckpt (out, in)
        scale = delta.reshape(out_dim, in_dim // 32)
        # sync check: the V1 f32 initializer must be the dequantized GGUF tensor
        w_f32 = numpy_helper.to_array(inits[b]).astype(np.float32)
        b32 = in_dim // 32
        ref = (q_oi.astype(np.float32).reshape(out_dim, b32, 32) * scale[:, :, None]).reshape(out_dim, in_dim)
        if tuple(consumer_layout) != ckpt_layout:
            ref = ref.T
        amp = float(np.abs(w_f32).max())
        d = float(np.abs(w_f32 - ref).max())
        if d > SYNC_REL_THRESHOLD * max(amp, 1e-30):
            raise SystemExit(f"STOP: {b} (GGUF {gname}): V1 weight differs from the "
                             f"dequantized GGUF tensor by {d:.3e} > "
                             f"{SYNC_REL_THRESHOLD:.0%} of amplitude {amp:.3e} "
                             f"— V1 and the GGUF are out of sync")
        # (a) int8 initializer in place (same name); (b)+(c) scale + DQ chain
        inits[b].CopyFrom(numpy_helper.from_array(q_oi.astype(np.int8), name=b))
        chain_nodes, shape_inits, scale_name, dq_out = build_dq_chain(
            b, out_dim, in_dim, consumer_layout, ckpt_layout)
        new_inits.append(numpy_helper.from_array(scale.astype(np.float32), name=scale_name))
        new_inits.extend(shape_inits)
        cons = consumers.get(b, [])
        if not cons:
            raise SystemExit(f"STOP: weight {b} has no consumers")
        for c in cons:
            for i, inp in enumerate(c.input):
                if inp == b:
                    c.input[i] = dq_out
        insertions.append((cons[0], chain_nodes))

    for i in new_inits:
        g.initializer.append(i)
    # drop stale value_info FLOAT declarations of the now-int8 weights
    converted_names = {p[1] for p in plan}
    keep = [v for v in g.value_info if v.name not in converted_names]
    del g.value_info[:]
    g.value_info.extend(keep)
    # topological order: insert each chain immediately before its earliest
    # consumer (appending at the tail fails onnx.checker full_check)
    node_list = list(g.node)
    pos = {id(n): i for i, n in enumerate(node_list)}
    for consumer, chain in sorted(insertions, key=lambda p: -pos[id(p[0])]):
        node_list[pos[id(consumer)] : pos[id(consumer)]] = chain
    del g.node[:]
    g.node.extend(node_list)

    # -- pass 3: assertions ------------------------------------------------------
    ops_after = Counter(n.op_type for n in g.node)
    if ops_after["Gemm"] != ops_before["Gemm"] or ops_after["MatMul"] != ops_before["MatMul"]:
        raise SystemExit("STOP: Gemm/MatMul node counts changed")
    n_dq = sum(1 for n in g.node if n.op_type == "Mul" and n.name.startswith("dq_"))
    int8_inits = [i for i in g.initializer if i.data_type == TensorProto.INT8]
    if len(int8_inits) != len(plan):
        raise SystemExit(f"STOP: int8 inits {len(int8_inits)} != converted {len(plan)}")
    if n_dq != len(plan):
        raise SystemExit(f"STOP: DQ Mul nodes {n_dq} != converted {len(plan)}")
    eps_after = count_eps_sites(g)
    if eps_after != eps_before:
        raise SystemExit(f"STOP: eps sites changed {eps_before} -> {eps_after}")
    # every converted GEMM B input is now fed by a DQ-chain output (f32)
    node_by_out = {o: n for n in g.node for o in n.output if o}
    for node, b, gname, ckpt_layout, consumer_layout in plan:
        prod = node_by_out.get(node.input[1])
        if prod is None:
            raise SystemExit(f"STOP: {node.name}: weight input not fed by DQ chain")
        if b in via_transpose:
            # MatMul(X, Transpose(W)): the surviving graph Transpose now takes
            # the DQ chain's (out,in) output and emits (in,out) for the MatMul
            if (prod.op_type != "Transpose"
                    or prod.input[0] not in node_by_out
                    or not node_by_out[prod.input[0]].name.startswith("dq_")):
                raise SystemExit(f"STOP: {node.name}: Transpose-B weight not "
                                 f"fed by DQ chain")
        elif not prod.name.startswith("dq_"):
            raise SystemExit(f"STOP: {node.name}: weight input not fed by DQ chain")

    # -- validate + save -----------------------------------------------------------
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(out_path))
    try:
        ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    except Exception as e:
        raise SystemExit(f"STOP: ORT session load of {out_path} failed: {e}")
    size = out_path.stat().st_size
    print("onnx checker full: OK; ORT session load: OK", flush=True)
    print(f"initializers: int8={len(int8_inits)} (converted) / "
          f"f32+others={len(g.initializer) - len(int8_inits)} left as-is", flush=True)
    print(f"output: {out_path}  size={size / 1e6:.2f} MB", flush=True)
    print("OK", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", type=Path, required=True,
                    help="V1 fp32 vocals ONNX (export/to_vocals_fp32.py output)")
    ap.add_argument("--gguf", type=Path, required=True,
                    help="BS-RoFormer-SW-6stem-q8_0.gguf (the CLI's block-32 q8_0 weights)")
    ap.add_argument("--out", type=Path, required=True, help="output .onnx path")
    args = ap.parse_args()
    build_v2(args.v1, args.gguf, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
