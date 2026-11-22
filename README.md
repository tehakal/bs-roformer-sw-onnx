# bs-roformer-sw-onnx

ONNX port, inference pipeline, and export tooling for **BS-RoFormer
SW-Fixed** — 6-stem music source separation (bass, drums, other, vocals,
guitar, piano) at 44.1 kHz stereo, 174.7 M params.

- **Weights (HF, two repos):**
  - [koidn/bs-roformer-sw-onnx](https://huggingface.co/koidn/bs-roformer-sw-onnx) —
    6-stem fp32, 709 MB
  - [koidn/bs-roformer-sw-onnx-vocals](https://huggingface.co/koidn/bs-roformer-sw-onnx-vocals) —
    vocals-only, four variants (fp32 + 3× int8), 58–211 MB
- **This repo:** the verified NumPy inference pipeline + CLI, and the
  scripts that reproduce every published ONNX artifact from the checkpoint.

The ONNX files are **mask graphs**, not end-to-end audio models: one forward
consumes the STFT of a 13.35 s chunk and returns complex masks. The
surrounding pipeline (STFT → 588,800-sample chunking with 50 % overlap-add
→ mask → per-frame zero-DC → ISTFT) is the C++-exact algorithm from
[BSRoformer.cpp](https://github.com/chenmozhijin/BSRoformer.cpp) (MIT),
ported to NumPy and verified end-to-end.

## Install

```bash
pip install .              # inference (numpy, onnxruntime, soundfile)
pip install .[export]      # + torch, onnx, gguf: regenerate the artifacts
pip install .[dev]         # + pytest
```

## Usage

```python
import soundfile as sf
from bsroformer_sw_onnx import Splitter

splitter = Splitter(repo_id="koidn/bs-roformer-sw-onnx")  # downloads 709 MB
mix, sr = sf.read("song.wav", dtype="float32", always_2d=True)  # 44.1 kHz stereo
stems = splitter.separate(mix, sr=sr)   # {bass, drums, other, vocals, guitar, piano}
sf.write("vocals.wav", stems["vocals"], sr)
```

CLI:

```bash
bsroformer-split song.wav --model bs_roformer_sw6.onnx --out-dir stems/
bsroformer-split song.wav --file bs_roformer_sw6_vocals_int8dyn_pc.onnx --stems vocals
```

(6-stem weights from `koidn/bs-roformer-sw-onnx`, vocals weights from
`koidn/bs-roformer-sw-onnx-vocals`.)

Files of any length work (verified to 28.98 s / 7 chunks including the
C++ border reflect-pad path). Speed on a 14-core CPU: ~44 s per 13.35 s
chunk (fp32), ~1.25× faster with the int8dyn vocals variants.

## Repo map

```
src/bsroformer_sw_onnx/
  contract.py    geometry/constants: stems, STFT, chunking, graph I/O
  stft.py        STFT/ISTFT + mask (un)packing (C++ stft.h / inference.cpp, numpy)
  geometry.py    chunking, border reflect-pad, crossfade, overlap-add (C++ exact)
  pipeline.py    process_chunk + separate (model injected as a callable)
  infer.py       OnnxMaskModel (ORT session) + Splitter (HF download, dict API)
  cli.py         bsroformer-split
export/
  model.py               PyTorch reconstruction (strict 1:1 ckpt load; parity reference)
  to_onnx.py             6-stem fp32 export (dynamo + eps audit + checker + ORT load)
  to_vocals_fp32.py      V1 vocals fp32 (vocals stem remap + 111-site eps patch)
  to_vocals_int8wo.py    V2 vocals int8wo block-32 (GGUF q8_0 weights + runtime DQ)
  to_vocals_int8dyn.py   V3 vocals dynamic int8, per-tensor
  to_vocals_int8dyn_pc.py V3c vocals dynamic int8, per-channel
                         (one builder per published artifact; build order and
                         guards in export/README.md)
tests/           18 model-free tests pinning the ported STFT/OA/DC semantics
docs/
  verification.md  acceptance numbers (vs float reference and vs q8_0 CLI)
  quantization.md  why 6-stem int8 failed; why vocals int8 passes
examples/quickstart.py
```

## Quality in one line

The fp32 ONNX pipeline reproduces the float PyTorch reference to ≤ 1.6e-6
max abs diff (all stems, both reference clips) — **the conversion adds no
measurable error** — and sits at or above the production q8_0 CLI
(per-stem corr 0.9874–0.99995 vs CLI; the residual is the CLI's own q8_0
weights and its ~0.7 % numeric floor). Details:
[docs/verification.md](docs/verification.md).

## Status & pre-push gate

- `stft.py` / `geometry.py` / `pipeline.py` are faithful ports of the
  verified reference code and pass the model-free test suite (18 tests).
- `infer.py` / `cli.py` are written against the same contract but have not
  yet been run against the real ONNX artifacts **in this tree** — before
  publishing, run `Splitter` on the two reference clips and check
  docs/verification.md numbers (the experiment's reference wavs and
  per-chunk npys are on disk in the experiment tree).
- The `export/` builders are a cleanup of the experiment's export flow:
  one script per published artifact, all fail-loud guards kept (see
  export/README.md). They compile and are reviewed, but have not been
  re-run in this tree — before publishing, regenerate the artifacts and
  check the published sizes/sha256 in export/README.md.

## License & provenance

Code: MIT (see LICENSE). The underlying checkpoint has **no declared
license** and its original author's account is deleted — see the HF model
card for the current stance. The C++ reference is MIT (BSRoformer.cpp).
The model was reconstructed 1:1 from the checkpoint
(`BS-Rofo-SW-Fixed.ckpt`, sha256 `24e7d35e…`) mirrored at
[remy-st/BS-ROFO-SW-Fixed](https://huggingface.co/remy-st/BS-ROFO-SW-Fixed).
