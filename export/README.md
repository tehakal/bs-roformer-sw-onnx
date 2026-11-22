# Export tooling

Regenerates every ONNX artifact published at
[huggingface.co/koidn/bs-roformer-sw-onnx](https://huggingface.co/koidn/bs-roformer-sw-onnx)
and
[huggingface.co/koidn/bs-roformer-sw-onnx-vocals](https://huggingface.co/koidn/bs-roformer-sw-onnx-vocals)
from the original checkpoint. One builder per published artifact; each runs
fail-loud guards and never writes its output after a failed check.

Install the heavier deps first: `pip install .[export]` (torch, onnx, gguf, PyYAML).

## Inputs (all from the checkpoint mirror)

| file | where | sha256 |
|------|-------|--------|
| `BS-Rofo-SW-Fixed.ckpt` | [remy-st/BS-ROFO-SW-Fixed](https://huggingface.co/remy-st/BS-ROFO-SW-Fixed) | `24e7d35e…` (see `SHA256SUMS` there) |
| `BS-Rofo-SW-Fixed.yaml` | same repo | `f9fada9f…` |
| `BS-RoFormer-SW-6stem-q8_0.gguf` | same repo | `e4c53c33…` (only needed for V2) |

## Scripts (one per published artifact)

| script | produces | published sha256 (first 16) |
|--------|----------|------------------------------|
| `to_onnx.py` | 6-stem fp32 mask graph (709,285,114 B, opset 18, static T=1151) | `f8b5d6cf72a4ee6e` |
| `to_vocals_fp32.py` | V1 vocals fp32 (211,347,923 B, single file) | `47f10902c6b985a0` |
| `to_vocals_int8wo.py` | V2 vocals int8wo block-32 (66,173,692 B) | `a742dd31d5cdef70` |
| `to_vocals_int8dyn.py` | V3 vocals dynamic int8, per-tensor (58,287,220 B) | `82b2a7a9edc59d3a` |
| `to_vocals_int8dyn_pc.py` | V3c vocals dynamic int8, per-channel (59,095,814 B) | `57a9c374da322a6f` |

`model.py` is the PyTorch reconstruction (strict 1:1 load of the checkpoint,
1939 tensors, 174,656,500 params, 0 missing / 0 unexpected) and the parity
reference for the published ONNX files.

All builders take explicit paths; no special working directory is needed.

### 6-stem fp32

```bash
python export/to_onnx.py --ckpt BS-Rofo-SW-Fixed.ckpt \
    --yaml BS-Rofo-SW-Fixed.yaml --out bs_roformer_sw6.onnx
```

The script runs `onnx.checker` (full_check), an RMSNorm-eps audit (fails
loudly if the exporter dropped the `+1e-12` — the graph would produce NaN on
zero-padded chunk tails), and an ORT session load.

**Re-export is not expected to be bit-identical** across torch builds: the
published 709 MB file is the *optimized* graph + a 111-site post-export eps
patch; `to_onnx.py` defaults to `optimize=False` (a mathematically identical,
unoptimized graph). Before relying on a re-export, verify parity against the
published file (same input → mask max|d| expected ~1e-6, f32 accumulation
noise).

### Vocals variants

V1 first (the other three variants are built **from V1**):

```bash
python export/to_vocals_fp32.py --ckpt BS-Rofo-SW-Fixed.ckpt \
    --yaml BS-Rofo-SW-Fixed.yaml --out bs_roformer_sw6_vocals.onnx
```

V1 is the num_stems=1 export: the checkpoint's vocals head
(`mask_estimators.3.*`) is remapped to `mask_estimators.0.*` before a strict
load, and the exporter's dropped RMSNorm eps is re-inserted at exactly the
111 norm sites (count checked at patch time and on the saved file).

Then, independently:

```bash
# V2: the CLI's exact block-32 q8_0 weights, dequantized to f32 at runtime
python export/to_vocals_int8wo.py --v1 bs_roformer_sw6_vocals.onnx \
    --gguf BS-RoFormer-SW-6stem-q8_0.gguf \
    --out bs_roformer_sw6_vocals_int8wo_b32.onnx

# V3 / V3c: ORT dynamic int8 (per-tensor / per-channel weights), after
# folding const-Transpose linears so MatMulConstBOnly sees them
python export/to_vocals_int8dyn.py --v1 bs_roformer_sw6_vocals.onnx \
    --out bs_roformer_sw6_vocals_int8dyn.onnx
python export/to_vocals_int8dyn_pc.py --v1 bs_roformer_sw6_vocals.onnx \
    --out bs_roformer_sw6_vocals_int8dyn_pc.onnx
```

Each variant builder fails loudly instead of writing a bad artifact:

- **V2** checks the GGUF tensor census (881 q8_0 + 1058 f32), the weight
  name mapping (inlined from the BSRoformer.cpp converter; every linear
  weight must map by name to a GGUF tensor), and per-weight that V1's f32
  values match the dequantized GGUF blocks within 1 % of amplitude; the
  rewrite preserves the Gemm/MatMul census, the 111 eps sites, and feeds
  every converted weight through its dequant chain.
- **V3 / V3c** fold every `MatMul(x, Transpose(W))` into a pre-transposed
  initializer (per-slot bit-identity asserted — without the fold,
  `MatMulConstBOnly` quantization skips those linears and the artifact
  comes out far larger), then verify ORT load, `onnx.checker` full_check,
  an output-size window, the IntegerOps op census, and the weight-scale
  shapes (all scalar for V3, all 1-D per-channel for V3c).

### Heaviness

Every export traces a full 1151-frame chunk: ~3–7 min wall, multi-GB peak
RAM. Run one at a time; don't run forwards in parallel on the same host.
