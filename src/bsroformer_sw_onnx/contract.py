"""Machine-readable contract for the BS-RoFormer SW ONNX artifacts.

Single source of truth for the geometry/constants shared by stft.py,
geometry.py, pipeline.py, infer.py and the CLI. Mirrors
config.json in the Hugging Face repo (koidn/bs-roformer-sw-onnx).

All values are the verified C++-exact pipeline parameters (BSRoformer.cpp
inference.cpp / stft.h), confirmed end-to-end against the production q8_0
CLI (see docs/verification.md).
"""

from __future__ import annotations

SAMPLE_RATE = 44100
CHANNELS = 2

# --- model / checkpoint -----------------------------------------------------
PARAMS = 174_656_500
CKPT_SHA256 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"

NUM_STEMS = 6
STEM_NAMES = ("bass", "drums", "other", "vocals", "guitar", "piano")
VOCALS_INDEX = 3

# --- STFT (C++ stft::compute_stft / compute_istft) --------------------------
N_FFT = 2048
HOP = 512
WIN = 2048
N_FREQ = N_FFT // 2 + 1  # 1025
PAD = N_FFT // 2  # center padding, 1024
STFT_NORMALIZED = False  # unnormalized forward, 1/n inverse
ZERO_DC = True  # zero bin 0 of every stem after masking

# --- chunking / overlap-add (C++ ProcessOverlapAdd, num_overlap=2) ----------
CHUNK = 588_800  # bs_roformer.default_chunk_size samples (13.35 s @ 44.1 kHz)
NUM_OVERLAP = 2
STEP = CHUNK // NUM_OVERLAP  # 294400
FADE = CHUNK // 10  # 58880
BORDER = CHUNK - STEP  # 294400 (border reflect-pad length)
COUNTER_GUARD = 1e-4  # counter < guard -> 1.0 (C++)
T = 1151  # static frame count per full chunk: 1 + (CHUNK + 2*PAD - N_FFT) // HOP
ROW_FEATURES = 4 * N_FREQ  # 4100 rows = 1025 bins x [re_L, im_L, re_R, im_R]

# --- ONNX graph contract -----------------------------------------------------
IN_NAME = "stft_chunk"  # (4100, 1151) f32
OUT_NAME = "masks"  # (4100, S, 1151) f32, re/im row pairs, same row order as input
OPSET = 18

__all__ = [n for n in dir() if n.isupper()]
