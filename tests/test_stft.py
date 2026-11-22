"""STFT/ISTFT port checks (model-free).

Ports the no-model selftest of the verified reference
(experiment `export/torch_reference.py --selftest`), now against the pure
numpy implementation.
"""

from __future__ import annotations

import numpy as np

from bsroformer_sw_onnx.contract import CHUNK, N_FREQ, T
from bsroformer_sw_onnx.stft import (
    cplus_reflect_pad,
    istft_center,
    mask_stereo,
    pack_model_input,
    stft_center,
)

PAD = 1024


def _literal_cplus_pad(x: np.ndarray, pad: int) -> np.ndarray:
    """The C++ compute_stft padding loops, written literally."""
    n = x.size
    left = np.empty(pad, np.float32)
    for i in range(pad):
        src = pad - i
        if src >= n:
            src = n - 1
        left[i] = x[src]
    right = np.empty(pad, np.float32)
    for i in range(pad):
        src = n - 2 - i
        if src < 0:
            src = 0
        right[i] = x[src]
    return np.concatenate([left, x, right]).astype(np.float32)


def test_reflect_pad_matches_cplus_loop():
    rng = np.random.default_rng(0)
    for n in (CHUNK, 2500, 500, 100):
        x = rng.standard_normal(n).astype(np.float32)
        assert np.array_equal(cplus_reflect_pad(x, PAD), _literal_cplus_pad(x, PAD)), n


def test_stft_shape_full_chunk():
    x = np.random.default_rng(1).standard_normal(CHUNK).astype(np.float32)
    S = stft_center(x)
    assert S.shape == (N_FREQ, T), S.shape
    assert S.dtype == np.complex64


def test_stft_istft_roundtrip():
    rng = np.random.default_rng(2)
    chunk = np.zeros(CHUNK, dtype=np.float32)
    n = 370_026  # the standard short clip length
    chunk[:n] = rng.standard_normal(n).astype(np.float32)
    rt = istft_center(stft_center(chunk), CHUNK)
    assert rt.shape == (CHUNK,)
    assert float(np.abs(rt - chunk).max()) < 1e-4


def test_pack_mask_stereo_identity():
    rng = np.random.default_rng(3)
    SL = stft_center(rng.standard_normal(CHUNK).astype(np.float32))
    SR = stft_center(rng.standard_normal(CHUNK).astype(np.float32))
    x = pack_model_input(SL, SR)
    assert x.shape == (4 * N_FREQ, T) and x.dtype == np.float32
    m = x[:, None, :]  # identity "mask" (4100, 1, T)
    M = mask_stereo(m, 0)
    assert M.shape == (2, N_FREQ, T)
    assert np.array_equal(M[0].real, SL.real) and np.array_equal(M[0].imag, SL.imag)
    assert np.array_equal(M[1].real, SR.real) and np.array_equal(M[1].imag, SR.imag)


def test_zero_dc_row_layout():
    rng = np.random.default_rng(4)
    S = stft_center(rng.standard_normal(CHUNK).astype(np.float32))
    x = pack_model_input(S, S)
    # row 4k = re_L(k): compare against the raw rfft of the padded signal
    assert np.allclose(x[0::4], S.real, rtol=0, atol=0)
    assert np.allclose(x[1::4], S.imag, rtol=0, atol=0)
