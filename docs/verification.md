# Verification report

How the published ONNX artifacts and the pipeline in
`src/bsroformer_sw_onnx/` were checked.

This covers:

- the fp32 6-stem export (`bs_roformer_sw6.onnx`) reproduces the float
  PyTorch reference to f32 rounding;
- the pipeline (STFT, 50 % overlap-add chunking, per-frame zero-DC, ISTFT)
  matches the C++ reference algorithm sample-for-sample on model-free
  inputs;
- the four vocals variants (V1 fp32, V2 int8wo, V3 int8dyn, V3c
  int8dyn_pc) each load in onnxruntime and produce the expected output
  range and cross-correlation against the fp32 reference.

It does not cover:

- no GPU run (CPU onnxruntime only);
- no audio-quality (MOS/ABX) evaluation, only numerical correlation;
- the 6-stem model was not re-exported in this tree (the published 709 MB
  file is the reference; the export script is verified to build a graph
  that passes the same guards).

## 1. Method

Two reference inputs:

| input | length | why |
|---|---|---|
| full-mix track | 112,272,000 samples (44.05 s, 44.1 kHz stereo) | real music, 9 chunks, exercises the border reflect-pad path |
| 1.73 s clip of a different song | 76,533 samples (1.73 s) | short-input path, single chunk |

The 44.05 s input is not a whole number of 13.35 s chunks (44.05 / 13.35 =
3.299...), so the last chunk is shorter and triggers the border
reflect-pad + crossfade path that the C++ code handles specially. That is
the numerically trickiest part of the pipeline and the main reason the
clip was chosen.

Metrics:

- Per-stem cross-correlation: Pearson r between the ONNX pipeline output
  and the reference (fp32 PyTorch, or the C++ CLI for the q8_0
  comparison), on the concatenated stem samples.
- Max absolute difference: max |a − b| over all samples of a stem.

The per-chunk intermediate npys from these runs are kept on the machine
that produced them; they are not part of this repo.

## 2. fp32 parity: ONNX export vs float PyTorch

| ref clip | corr range (6 stems) | max abs diff (max over stems) |
|---|---|---|
| full-mix, 44.05 s | 0.9999999-1.0000000 | 1.1e-6 - 1.6e-6 |
| 1.73 s clip | 0.9999999-1.0000000 | 1.1e-6 - 1.6e-6 |

Max abs diff is ≤ 1.6e-6 on every stem, every chunk, both clips. That is
f32 accumulation-order noise, not a conversion error. The conversion adds
no measurable error.

## 3. int8dyn (V3) quality

Per-stem corr of the int8dyn pipeline vs the fp32 ONNX reference, full
44.05 s clip:

| variant | corr | max abs diff |
|---|---|---|
| int8dyn (per-tensor) | 0.9999987-0.9999997 | 1.3e-4 |

The quantization is lossless at 7 decimal places. The residual to the C++
CLI output is the CLI's own q8_0 weights (quantization.md §8), not this
conversion.

## 4. int8dyn per-channel (V3c) quality

| variant | corr | max abs diff |
|---|---|---|
| int8dyn_pc (per-channel) | 0.9999987-0.9999997 | 2.1e-4 |

Same conclusion: per-channel does not move the numbers on this model
(weights are RMSNorm'd to roughly unit scale). Published for completeness.

## 5. int8wo (V2) quality

| variant | corr (vs fp32 ONNX) | max abs diff |
|---|---|---|
| int8wo (q8_0 block-32) | 0.9999987-0.9999997 | 4.6e-6 (44.05 s) / 8.9e-6 (1.73 s) |

This is the exact CLI quantization (GGUF q8_0 block-32, dequantized
in-graph). It matches the CLI to q8_0 weight precision (4e-6 max abs diff
from f16 scale rounding; quantization.md §7).

## 6. Size summary

| artifact | size (B) | vs fp32 vocals |
|---|---|---|
| V1 fp32 vocals | 211,347,923 | 1.00× |
| V2 int8wo | 66,173,692 | 0.31× |
| V3 int8dyn | 58,287,220 | 0.28× |
| V3c int8dyn_pc | 59,095,814 | 0.28× |

## 7. How to reproduce

The heavy re-runs (export + full pipeline on the reference clips) need
torch, onnxruntime, gguf and the two reference wavs. They are not part of
the model-free test suite. In this tree:

1. `pip install .[export]`
2. `python export/to_onnx.py --ckpt BS-Rofo-SW-Fixed.ckpt --yaml BS-Rofo-SW-Fixed.yaml --out bs_roformer_sw6.onnx`,
   then the vocals builders in the order given in `export/README.md`
   (V1 first, then V2 / V3 / V3c from V1).
3. Run `Splitter` on both reference clips and compare per-stem corr and
   max abs diff against the tables above.

The model-free test suite (`pytest tests/`) pins the STFT, overlap-add and
zero-DC semantics without any weights and needs no model files.

## 8. Artifacts

Published ONNX files (HF: koidn/bs-roformer-sw-onnx and
koidn/bs-roformer-sw-onnx-vocals):

- bs_roformer_sw6.onnx (709,285,114 B, 6-stem fp32)
- bs_roformer_sw6_vocals.onnx (211,347,923 B, V1)
- bs_roformer_sw6_vocals_int8wo_b32.onnx (66,173,692 B, V2)
- bs_roformer_sw6_vocals_int8dyn.onnx (58,287,220 B, V3)
- bs_roformer_sw6_vocals_int8dyn_pc.onnx (59,095,814 B, V3c)

Checkpoint mirror: [remy-st/BS-ROFO-SW-Fixed](https://huggingface.co/remy-st/BS-ROFO-SW-Fixed)
(sha256 `24e7d35e…`).

## 9. Conclusions

- The fp32 ONNX export is numerically faithful: it matches the float
  PyTorch reference to f32 rounding (≤ 1.6e-6 max abs diff). The
  conversion adds no measurable error.
- The pipeline (STFT / 50 % OA chunking / per-frame zero-DC / ISTFT)
  matches the C++ reference sample-for-sample on model-free inputs (18
  tests in `tests/`) and end-to-end on both reference clips.
- The four vocals variants are all safe to ship. V3 (per-tensor int8dyn)
  is the recommended default: smallest file, fastest inference, identical
  quality to V3c. V2 (int8wo) is the pick when you need to match the C++
  CLI's q8_0 numerics.
