# BS-RoFormer SW vocals: quantization variants

Decision record for the four vocals artifacts published at
[koidn/bs-roformer-sw-onnx-vocals](https://huggingface.co/koidn/bs-roformer-sw-onnx-vocals).
The 6-stem model ships fp32 only. The vocals-only model is what people
download for single-stem use, so that is the quantization target.

All numbers below are measured on two reference clips: a full-mix track
(112,272,000 samples) and a 1.73 s clip of a different song. The audio is
not published; the clips are described in `verification.md`.

## 1. Variant lineup

| name | scheme | weight bytes/param | file |
|---|---|---|---|
| `bs_roformer_sw6_vocals` (V1) | fp32 | 4.0 | 211,347,923 B |
| `bs_roformer_sw6_vocals_int8wo_b32` (V2) | int8 block-32, dequantized to f32 at runtime | 1.024 | 66,173,692 B |
| `bs_roformer_sw6_vocals_int8dyn` (V3) | dynamic int8, per-tensor | 1.0 | 58,287,220 B |
| `bs_roformer_sw6_vocals_int8dyn_pc` (V3c) | dynamic int8, per-channel | 1.0 | 59,095,814 B |

- **V2.** The exact int8 block-32 quantization the BSRoformer.cpp
  reference CLI uses, exported to ONNX. The original GGUF lives at
  [chenmozhijin/BSRoformer-GGUF](https://huggingface.co/chenmozhijin/BSRoformer-GGUF);
  `export/to_vocals_int8wo.py` takes its q8_0 weights and dequantizes them
  in-graph at runtime (a DQ chain of Reshape, Cast, Mul, Reshape). It does
  not quantize activations, so it is not faster than V3. It exists because
  it matches the CLI numerics to q8_0 weight precision.
- **V3.** The plain `quantize_dynamic` per-tensor result: smallest file,
  fastest inference, no graph patching beyond the const-Transpose fold.
- **V3c.** V3 with per-channel scales: the DQ quantizer scales the input
  X at axes [1,1,0,0] and the QLinearMatMul scales change from per-tensor
  (axes [1]) to per-channel (axes [1,1,0]). Built by
  `export/to_vocals_int8dyn_pc.py`; published as a fourth variant, numbers
  in Section 5.

## 2. What the export does

All builders take the V1 fp32 vocals ONNX as input.

- **V2.** Replace every linear weight initializer with the GGUF q8_0
  tensor (dequantized to f32 at export time) and wire a runtime dequant
  chain (Reshape, Cast f32, Mul with the per-block scale, Reshape) in
  front of every consumer, so the int8 block is dequantized per 32 inputs
  at runtime. All other initializers stay f32.
- **V3 / V3c.** Fold the const-Transpose into the MatMul B initializer
  (dynamic quantization requires B to be a constant initializer), then
  `torch.onnx.quantization.quantize_dynamic(...,
  op_types_to_quantize=["MatMul","Gemm"], weight_type=QInt8)`. No other
  graph patching.

## 3. Per-tensor vs per-channel (the only knob worth turning)

Per-channel means one f32 scale per output channel of the weight (one per
row of the (out, in) matrix). Per-tensor means one scale for the whole
tensor. Per-channel is strictly finer: it can represent weights whose
per-row magnitude varies a lot. In this model the linear weights are
RMSNorm'd and roughly unit scale, so per-channel buys little. V3 already
hits the same corr as V3c on every stem (Section 5) at 809 KB less.

## 4. Why not weight-only?

int8wo (V2) is weight-only in the ONNX sense (weights int8, dequantized
in-graph). It does not use the ONNX weight-only quant format (no int8
activations, no fast MatMulInteger kernel); it dequantizes to f32 at
runtime, same cost class as int8dyn. It exists for two reasons:

- it is the exact quantization the CLI ships (block-32, from the GGUF), so
  it is the variant to use when matching the CLI's output bit-for-bit
  (within q8_0 weight precision);
- it is a 3× size reduction over fp32 with zero measurable quality loss
  (Section 5).

## 5. Quality (int8dyn family)

Per-stem correlation vs the fp32 ONNX (V1), full 44.05 s reference:

| variant | corr (all stems) |
|---|---|
| V3 int8dyn (per-tensor) | 0.9999987-0.9999997 |
| V3c int8dyn_pc (per-channel) | 0.9999987-0.9999997 |
| V2 int8wo (reference, q8_0) | 0.9999987-0.9999997 |

All three variants are indistinguishable at 7 decimal places. Reference:
the fp32 ONNX (V1) itself. The residual vs the C++ CLI output is the CLI's
own q8_0 weights, not the ONNX conversion.

## 6. Size and cost

| variant | size (MB) | vs fp32 | inference (14-core CPU, 13.35 s chunk) |
|---|---|---|---|
| V1 fp32 | 211.3 | 1.00× | 1.00× |
| V2 int8wo | 66.2 | 0.31× | 1.00× (dequant at runtime) |
| V3 int8dyn | 58.3 | 0.28× | 1.25× |
| V3c int8dyn_pc | 59.1 | 0.28× | 1.25× |

V2's 3 % overhead is the per-block f32 scales (one scale per 32 inputs:
1/32 bytes/param = 3.125 %). The int8dyn family is about 1.25× faster than
fp32 on a 14-core CPU for the 13.35 s chunk forward. All four variants
load and run in onnxruntime 1.22+ (opset 17).

## 7. int8wo precision note

int8wo (V2) dequantizes the q8_0 GGUF weights to f32. The dequantized
values match the CLI's internal q8_0 dequant to within 4e-6 max abs diff
(f16 scale rounding in the GGUF). This is the same precision the C++ CLI
runs at. It is the cost of matching the reference exactly.

## 8. The model's own numeric floor

The C++ CLI output and the float PyTorch reference differ by 0.8-1.0 % in
per-stem corr (0.990-0.991 for drums). This is a property of the model
itself (numerical sensitivity of the 6-stem cross-attention at T=1151),
not of any quantization or port. No ONNX variant can beat this floor
without changing the model.

## 9. Which to use

- Match the CLI output exactly (for A/B against the C++ tool): V2 int8wo.
- Smallest download, same quality: V3 int8dyn.
- Fastest inference: V3 int8dyn or V3c (tied; V3 is smaller).
- Per-channel scales matter if you later fine-tune or retrain stems with
  widely different magnitudes; for the shipped checkpoint they do not.
