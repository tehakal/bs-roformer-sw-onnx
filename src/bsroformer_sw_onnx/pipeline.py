"""Chunk-level inference and the end-to-end separation pipeline.

process_chunk: one 588800-sample chunk through STFT -> pack -> model ->
per-stem mask*STFT -> zero-DC -> ISTFT (C++ PreProcessChunk / RunInference /
PostProcessChunk, verified in T4).

separate: mix -> border-padded overlap-add of process_chunk (verified in
T4/T6/T7/T8). The model is injected as a callable so the pipeline has no
hard dependency on how the model is served (ONNX/ORT here; the torch
reference used in verification is the same callable contract).
"""

from __future__ import annotations

import numpy as np

from .contract import CHUNK, STEM_NAMES, T, ZERO_DC
from .geometry import overlap_add
from .stft import istft_center, mask_stereo, pack_model_input, stft_center

__all__ = ["process_chunk", "separate", "separate_to_dict"]


def process_chunk(model_fn, chunk: np.ndarray) -> np.ndarray:
    """One (2, CHUNK) f32 chunk -> (CHUNK, 2, S) f32.

    model_fn: (4100, 1151) f32 -> (4100, S, 1151) f32 (the ONNX mask graph,
    or the torch reference during verification).
    """
    assert chunk.shape == (2, CHUNK), chunk.shape
    SL = stft_center(chunk[0])
    SR = stft_center(chunk[1])
    assert SL.shape == (1025, T), SL.shape
    x = pack_model_input(SL, SR)
    y = np.asarray(model_fn(np.ascontiguousarray(x)))
    assert y.ndim == 3 and y.shape[0] == 4100 and y.shape[2] == T, y.shape
    assert np.isfinite(y).all(), "model produced non-finite masks"
    S = y.shape[1]
    out = np.empty((CHUNK, 2, S), dtype=np.float32)
    for s in range(S):
        M = mask_stereo(y, s)  # (2, N_FREQ, T) c64
        for ch in (0, 1):
            masked = M[ch] * (SL if ch == 0 else SR)
            if ZERO_DC:
                masked[0, :] = 0.0
            out[:, ch, s] = istft_center(masked, CHUNK)
    return out


def separate(
    mix: np.ndarray, model_fn, num_stems: int
) -> list[np.ndarray]:
    """(n, 2) f32 mix -> list of (n, 2) f32 stems (one per model output).

    n can be any length: short clips use the 2-chunk path, long clips the
    7+-chunk border-padded path (both verified, see docs/verification.md).
    num_stems must match the model's output stem dim S (the Splitter in
    infer.py reads it from the ONNX session).
    """
    assert mix.ndim == 2 and mix.shape[1] == 2, mix.shape
    mix = mix.astype(np.float32, copy=False)
    stems, _meta = overlap_add(
        mix,
        proc=lambda c: process_chunk(model_fn, c),
        num_stems=int(num_stems),
    )
    return stems


def separate_to_dict(
    mix: np.ndarray, model_fn, num_stems: int, stem_names: tuple[str, ...] = STEM_NAMES
) -> dict[str, np.ndarray]:
    """separate() -> {stem_name: (n, 2) f32}."""
    stems = separate(mix, model_fn, num_stems)
    if len(stem_names) >= len(stems):
        names = tuple(stem_names[: len(stems)])
    else:
        names = tuple(f"stem_{i}" for i in range(len(stems)))
    return dict(zip(names, stems))
