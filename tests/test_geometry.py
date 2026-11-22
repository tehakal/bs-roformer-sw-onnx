"""Chunking / border-pad / overlap-add geometry checks (model-free).

Encodes the exact T8-verified long-clip geometry (n=1,278,164 -> 7 chunks,
border reflect pad 294,400) and the T4 short-clip reduction (n=370,026 ->
2 chunks, no border pad), plus a partition-of-unity check of the whole
OA loop with an identity "model".
"""

from __future__ import annotations

import numpy as np

from bsroformer_sw_onnx.contract import BORDER, CHUNK, FADE, STEP
from bsroformer_sw_onnx.geometry import (
    build_padded,
    counter_profile,
    extract_chunk,
    get_window,
    offsets,
    overlap_add,
    window_for,
)

LONG_N = 1_278_164  # the 28.98 s long clip
SHORT_N = 370_026  # the 8.391 s short clip


def _identity_proc(num_stems: int):
    """proc: (2, CHUNK) -> (CHUNK, 2, S) with each 'stem' = the chunk itself."""

    def proc(chunk: np.ndarray) -> np.ndarray:
        return np.repeat(chunk.T[None, :, :], num_stems, axis=0).transpose(1, 2, 0)

    return proc


def test_get_window():
    w = get_window(CHUNK, FADE)
    assert w.dtype == np.float32
    assert w[0] == 0.0 and w[-1] == 0.0
    assert np.all(w[FADE : CHUNK - FADE] == 1.0)
    # literal C++ ramp (endpoints inclusive)
    i = np.arange(FADE, dtype=np.float32)
    ramp = (i / (FADE - 1)).astype(np.float32)
    assert np.array_equal(w[:FADE], ramp)
    assert np.array_equal(w[CHUNK - FADE :], (1.0 - ramp).astype(np.float32))
    # window_for: no fade-in on chunk 0 (its fade-out stays, starting at 1.0),
    # no fade-out on the last chunk (its fade-in stays, starting at 0.0)
    n_padded = 3 * STEP  # offsets 0, STEP, 2*STEP; last touches n_padded
    w0 = window_for(0, n_padded)
    assert np.all(w0[:FADE] == 1.0) and w0[CHUNK - FADE] == 1.0 and w0[-1] == 0.0
    wl = window_for(2 * STEP, n_padded)
    assert np.all(wl[CHUNK - FADE :] == 1.0) and wl[0] == 0.0 and wl[-1] == 1.0
    wm = window_for(STEP, n_padded)  # interior: full fades
    assert wm[0] == 0.0 and wm[-1] == 0.0


def test_extract_chunk_tails():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2 * CHUNK).astype(np.float32)
    # full chunk: identity
    assert np.array_equal(extract_chunk(x, 0, CHUNK), x[:CHUNK])
    # short tail <= C/2+1: zero-padded
    part = CHUNK // 4
    c = extract_chunk(x, len(x) - part, CHUNK)
    assert np.array_equal(c[:part], x[len(x) - part :])
    assert np.all(c[part:] == 0.0)
    # short tail > C/2+1: reflect tail (literal C++ index rule)
    part = CHUNK - 100_000
    c = extract_chunk(x, len(x) - part, CHUNK)
    pad_amount = CHUNK - part
    idx = np.clip(part - 2 - np.arange(pad_amount), 0, part - 1)
    assert np.array_equal(c[part:], x[len(x) - part :][idx])


def test_long_geometry_matches_t8():
    rng = np.random.default_rng(1)
    mix = rng.standard_normal((LONG_N, 2)).astype(np.float32)
    padded, pad_l, pad_r, n_padded = build_padded(mix)
    assert (pad_l, pad_r, n_padded) == (294_400, 294_400, 1_866_964)
    assert np.array_equal(padded, np.pad(mix, ((BORDER, BORDER), (0, 0)), mode="reflect"))
    offs = offsets(n_padded)
    assert offs == [0, 294_400, 588_800, 883_200, 1_177_600, 1_472_000, 1_766_400]
    part_lens = [min(CHUNK, n_padded - o) for o in offs]
    assert part_lens == [588_800] * 5 + [394_964, 100_564]
    # window edges: no fade-in on chunk 0, no fade-out on chunk 6
    assert np.all(window_for(0, n_padded)[:FADE] == 1.0)
    assert np.all(window_for(1_766_400, n_padded)[CHUNK - FADE :] == 1.0)


def test_short_reduces_to_t4():
    rng = np.random.default_rng(2)
    mix = rng.standard_normal((SHORT_N, 2)).astype(np.float32)
    padded, pad_l, pad_r, n_padded = build_padded(mix)
    assert (pad_l, pad_r) == (0, 0) and n_padded == SHORT_N
    assert offsets(n_padded) == [0, 294_400]


def test_counter_profile_real_region():
    rng = np.random.default_rng(3)
    mix = rng.standard_normal((LONG_N, 2)).astype(np.float32)
    counter, meta = counter_profile(mix)
    real = counter[BORDER : BORDER + LONG_N]
    assert real.min() >= 1.0 - 1e-9 and real.max() <= 2.0 + 1e-9, (real.min(), real.max())


def _assert_reconstruction(mix: np.ndarray):
    """Identity 'model' through the full OA loop must return the input."""
    stems, meta = overlap_add(mix, _identity_proc(1), num_stems=1)
    d = float(np.abs(stems[0] - mix).max())
    assert d < 5e-4, (d, meta)


def test_oa_identity_short():
    rng = np.random.default_rng(4)
    _assert_reconstruction(rng.standard_normal((SHORT_N, 2)).astype(np.float32))


def test_oa_identity_long():
    rng = np.random.default_rng(5)
    _assert_reconstruction(rng.standard_normal((LONG_N, 2)).astype(np.float32))
