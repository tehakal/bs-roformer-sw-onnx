"""Chunking, border reflect-pad, crossfade windows and the overlap-add loop.

Faithful port of the verified C++ ProcessOverlapAdd (BSRoformer.cpp
inference.cpp) as implemented in the experiment's `torch_reference.py`
(short clip, T4/T6/T7) and `t8_long_pipeline.py` (border-pad path, T8).
The f64 accumulation here is the verified T6/T7/T8 reassembly convention
(it matches the f32 C++ pipeline to <= 9.98e-7 on the short clip and to
the CLI floor on the 28.98 s long clip).

Geometry (num_overlap=2):
  C = 588800, step = C/2 = 294400, fade = C/10 = 58880, border = C - step.
  do_pad = (n > 2*border) and (border > 0)
    left:  dst[d] = x[clamp(pad_l - d)]   (x[pad_l], x[pad_l-1], ..., x[1]; skips x[0])
    right: dst[i] = x[clamp(n - 2 - i)]   (x[n-2], x[n-3], ...; skips x[n-1])
    == np.pad(x, border, mode="reflect") for n > border
  Chunking runs on the PADDED buffer: offsets 0, step, 2*step, ... < n_padded;
  part_len = min(C, n_padded - offset); a short final chunk with
  part_len > C/2 + 1 gets an in-chunk REFLECT right tail, otherwise zeros.
  Window: linear fade-in/out over `fade` samples (endpoints inclusive);
  offset 0 -> first `fade` samples forced to 1.0 (no fade-in);
  offset + step >= n_padded -> last `fade` samples forced to 1.0 (no fade-out).
  Crop + normalize: out[s, k, ch] = result[s, pad_l + k, ch] /
  counter[pad_l + k, ch] with counter < 1e-4 -> 1.0 (per channel).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contract import CHUNK, COUNTER_GUARD, FADE, STEP

__all__ = [
    "get_window",
    "extract_chunk",
    "build_padded",
    "offsets",
    "window_for",
    "counter_profile",
    "overlap_add",
    "OA2Meta",
]


def get_window(size: int, fade_size: int) -> np.ndarray:
    """C++ GetWindow: ones with linear fade-in/out over `fade_size` samples.

    Endpoints inclusive (divided by fade_size - 1): the fade-in starts at 0
    and the fade-out ends at 0, but its first sample is still 1.0. Overlap
    normalization is NOT by window sums (adjacent window sums range 1..2);
    the C++ counter accumulates each chunk's window and divides, which is
    exact because every overlapping chunk carries the same sample value.
    """
    w = np.ones(size, dtype=np.float32)
    if fade_size > 1:
        i = np.arange(fade_size, dtype=np.float32)
        ramp = (i / (fade_size - 1)).astype(np.float32)
        w[:fade_size] *= ramp
        w[size - fade_size :] *= (1.0 - ramp).astype(np.float32)
    return w


def extract_chunk(padded: np.ndarray, i: int, C: int) -> np.ndarray:
    """C++ extract_chunk: min(C, remaining) samples from offset i into a
    zero chunk; if short and part_len > C/2+1, reflect-pad the right side."""
    remaining = padded.size - i
    part_len = min(C, remaining)
    chunk = np.zeros(C, dtype=np.float32)
    chunk[:part_len] = padded[i : i + part_len]
    if part_len < C and part_len > C // 2 + 1:
        pad_amount = C - part_len
        idx = np.clip(part_len - 2 - np.arange(pad_amount), 0, part_len - 1)
        chunk[part_len:] = chunk[idx]
    return chunk


def build_padded(
    mix: np.ndarray, num_overlap: int = 2
) -> tuple[np.ndarray, int, int, int]:
    """C++ border reflect pad (exact).

    mix (n, 2) f32 -> (padded (n_padded, 2) f32, pad_l, pad_r, n_padded).
    do_pad False -> padded is a copy of mix.
    """
    n = mix.shape[0]
    step = CHUNK // num_overlap
    border = CHUNK - step
    do_pad = (n > 2 * border) and (border > 0)
    pad_l = pad_r = border if do_pad else 0
    n_padded = n + pad_l + pad_r
    padded = np.empty((n_padded, 2), dtype=np.float32)
    if do_pad:
        li = np.clip(pad_l - np.arange(pad_l), 0, n - 1)  # x[pad_l], x[pad_l-1], ..., x[1]
        ri = np.clip(n - 2 - np.arange(pad_r), 0, n - 1)  # x[n-2], x[n-3], ...
        padded[:pad_l] = mix[li]
        padded[pad_l : pad_l + n] = mix
        padded[pad_l + n :] = mix[ri]
    else:
        padded[:] = mix
    return padded, pad_l, pad_r, n_padded


def offsets(n_padded: int, num_overlap: int = 2) -> list[int]:
    """Chunk offsets on the padded buffer: 0, step, 2*step, ... < n_padded."""
    step = CHUNK // num_overlap
    return list(range(0, n_padded, step))


def window_for(offset: int, n_padded: int, num_overlap: int = 2) -> np.ndarray:
    """C++ per-chunk window adjustment (f64 assembly convention)."""
    step = CHUNK // num_overlap
    w = get_window(CHUNK, FADE).astype(np.float64)
    if offset == 0:
        w[:FADE] = 1.0
    elif offset + step >= n_padded:
        w[CHUNK - FADE :] = 1.0
    return w


def counter_profile(
    mix: np.ndarray, num_overlap: int = 2
) -> tuple[np.ndarray, dict]:
    """Window-sum counter over the padded buffer (model-independent)."""
    n = mix.shape[0]
    step = CHUNK // num_overlap
    border = CHUNK - step
    do_pad = (n > 2 * border) and (border > 0)
    _, pad_l, _, n_padded = build_padded(mix, num_overlap)
    counter = np.zeros(n_padded, dtype=np.float64)
    i = 0
    while i < n_padded:
        part_len = min(CHUNK, n_padded - i)
        w = window_for(i, n_padded, num_overlap)
        counter[i : i + part_len] += w[:part_len]
        i += step
    return counter, {"do_pad": bool(do_pad), "pad_l": pad_l, "n_padded": n_padded}


@dataclass
class OA2Meta:
    n: int
    do_pad: bool
    pad_l: int
    pad_r: int
    n_padded: int
    step: int
    fade_size: int
    border: int
    offsets: list[int] = field(default_factory=list)
    part_lens: list[int] = field(default_factory=list)


def overlap_add(
    mix: np.ndarray,
    proc,
    num_stems: int,
    num_overlap: int = 2,
) -> tuple[list[np.ndarray], OA2Meta]:
    """Full C++ ProcessOverlapAdd (incl. border pad), serial, f64 accumulation.

    mix: (n, 2) f32.
    proc: (2, CHUNK) f32 chunk -> (CHUNK, 2, num_stems) f32 (one forward +
          per-stem ISTFT; see pipeline.process_chunk).
    Returns (stems, meta): stems[s] = (n, 2) f32, counter-normalized, cropped
    to the original length. For n <= 2*border this is exactly the verified
    short-clip path (T4/T6/T7 geometry).
    """
    n = mix.shape[0]
    step = CHUNK // num_overlap
    border = CHUNK - step
    do_pad = (n > 2 * border) and (border > 0)
    padded, pad_l, pad_r, n_padded = build_padded(mix, num_overlap)
    result = np.zeros((num_stems, n_padded, 2), dtype=np.float64)
    counter = np.zeros((n_padded, 2), dtype=np.float64)
    meta = OA2Meta(
        n=n,
        do_pad=bool(do_pad),
        pad_l=pad_l,
        pad_r=pad_r,
        n_padded=n_padded,
        step=step,
        fade_size=FADE,
        border=border,
    )
    i = 0
    while i < n_padded:
        part_len = min(CHUNK, n_padded - i)
        chunk = np.stack([extract_chunk(padded[:, ch], i, CHUNK) for ch in (0, 1)])
        window = window_for(i, n_padded, num_overlap)
        meta.offsets.append(i)
        meta.part_lens.append(part_len)
        chunk_stems = proc(chunk)  # (CHUNK, 2, S) f32
        assert chunk_stems.shape == (CHUNK, 2, num_stems), chunk_stems.shape
        for s in range(num_stems):
            for ch in (0, 1):
                result[s, i : i + part_len, ch] += (
                    chunk_stems[:part_len, ch, s].astype(np.float64) * window[:part_len]
                )
        # C++: counter updated once per sample, both channels, outside the stem loop
        counter[i : i + part_len, :] += window[:part_len, None]
        i += step
    stems = []
    for s in range(num_stems):
        o = np.empty((n, 2), dtype=np.float32)
        for ch in (0, 1):
            w = counter[pad_l : pad_l + n, ch]
            w = np.where(w < COUNTER_GUARD, 1.0, w)  # C++: if (w < 1e-4) w = 1.0
            o[:, ch] = (result[s, pad_l : pad_l + n, ch] / w).astype(np.float32)
        stems.append(o)
    return stems, meta
