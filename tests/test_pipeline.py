"""End-to-end pipeline checks with an identity-mask model (model-free).

The identity mask (re rows = 1, im rows = 0) makes the mask graph a no-op.
Two things the identity round-trip is NOT exact about, both by design:

1. ``ZERO_DC`` zeroes bin 0 of every STFT frame (2048 samples = 46 us),
   i.e. it removes the signal's local sub-~28 Hz content per frame, not a
   global constant. For audio-band content (music) the per-frame DC is the
   true DC offset and the round-trip is near-exact; for white noise it
   removes a smooth low-frequency component (measured: < 1% of its energy
   above 50 Hz, |h| < 0.06 for unit-variance noise).
2. f32 accumulation floors (~1e-6).

ORT-vs-torch parity with the real weights is covered by the published
artifacts + docs/verification.md; these tests pin the ported machinery.
"""

from __future__ import annotations

import numpy as np

from bsroformer_sw_onnx.contract import CHUNK, SAMPLE_RATE, T
from bsroformer_sw_onnx.pipeline import process_chunk, separate


def _identity_model(num_stems: int):
    """(4100, 1151) f32 -> (4100, S, 1151) f32 identity complex masks."""

    def model_fn(x: np.ndarray) -> np.ndarray:
        assert x.shape == (4100, T) and x.dtype == np.float32
        y = np.zeros((4100, num_stems, T), dtype=np.float32)
        y[0::4] = 1.0
        y[2::4] = 1.0
        return y

    return model_fn


def test_process_chunk_zero():
    out = process_chunk(_identity_model(6), np.zeros((2, CHUNK), dtype=np.float32))
    assert np.isfinite(out).all()
    assert np.all(out == 0.0)


def test_process_chunk_tone_near_exact():
    """Audio-band tone: per-frame DC leakage is the only error (~1e-2)."""
    t = np.arange(CHUNK, dtype=np.float64)
    tone = np.stack(
        [
            np.cos(2 * np.pi * 440.0 * t / SAMPLE_RATE),
            np.cos(2 * np.pi * 660.0 * t / SAMPLE_RATE),
        ]
    ).astype(np.float32)
    out = process_chunk(_identity_model(6), tone)
    for ch in (0, 1):
        d = float(np.abs(out[:, ch, 0] - tone[ch]).max())
        assert d < 2e-2, d


def test_process_chunk_linear():
    """Frame-DC removal is linear: L(2x) == 2 L(x) (up to f32)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, CHUNK)).astype(np.float32)
    m = _identity_model(1)
    l2 = process_chunk(m, (2.0 * x).astype(np.float32))
    l1 = process_chunk(m, x)
    d = float(np.abs(l2[:, :, 0] - 2.0 * l1[:, :, 0]).max())
    assert d < 2e-4, d


def test_process_chunk_dc_removal_is_lowpass():
    """The removed component h = x - L(x) must be low-frequency."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, CHUNK)).astype(np.float32)
    out = process_chunk(_identity_model(1), x)
    h = x[0] - out[:, 0, 0]
    assert float(np.abs(h).max()) < 0.065
    H = np.abs(np.fft.rfft(h.astype(np.float64))) ** 2
    bin50 = int(50 * CHUNK / SAMPLE_RATE)
    frac = float(H[bin50:].sum() / H.sum())
    assert frac < 0.01, frac


def test_separate_short_white_noise():
    rng = np.random.default_rng(2)
    n = 370_026
    mix = rng.standard_normal((n, 2)).astype(np.float32)
    stems = separate(mix, _identity_model(6), num_stems=6)
    assert len(stems) == 6 and all(s.shape == (n, 2) for s in stems)
    # bound = per-chunk frame-DC removal (<= ~0.06 for unit-variance noise)
    # + chunk-boundary effects; catches O(1) structural errors.
    d = float(np.abs(stems[0] - mix).max())
    assert d < 0.1, d


def test_separate_long_border_pad_white_noise():
    rng = np.random.default_rng(3)
    n = 1_278_164  # 7-chunk border reflect-pad path
    mix = rng.standard_normal((n, 2)).astype(np.float32)
    stems = separate(mix, _identity_model(1), num_stems=1)
    assert stems[0].shape == (n, 2)
    d = float(np.abs(stems[0] - mix).max())
    assert d < 0.1, d
