"""Quickstart: separate a 44.1 kHz stereo track with the 6-stem model.

Downloads bs_roformer_sw6.onnx (~709 MB) from the HF repo on first run.
For a local file, use Splitter(model_path="bs_roformer_sw6.onnx").
"""

import numpy as np
import soundfile as sf

from bsroformer_sw_onnx import Splitter

splitter = Splitter(
    repo_id="koidn/bs-roformer-sw-onnx",
    filename="bs_roformer_sw6.onnx",
)  # or: Splitter(model_path="/path/to/bs_roformer_sw6.onnx")

mix, sr = sf.read("song.wav", dtype="float32", always_2d=True)
assert sr == 44100, "resample to 44.1 kHz first"

stems = splitter.separate(mix, sr=sr)
# keys: bass, drums, other, vocals, guitar, piano -> (n, 2) f32

for name, stem in stems.items():
    sf.write(f"{name}.wav", stem, sr, subtype="FLOAT")
    print(f"{name:7s} rms={np.sqrt((stem.astype(np.float64) ** 2).mean()):.5f}")

# Vocals only (~3.4-12x smaller, int8dyn ~1.25x faster) lives in its own
# HF repo:
#   Splitter(repo_id="koidn/bs-roformer-sw-onnx-vocals",
#            filename="bs_roformer_sw6_vocals_int8dyn_pc.onnx",
#            num_stems=1, stem_names=("vocals",))
