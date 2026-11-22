"""STFT / ISTFT and mask (un)packing — pure NumPy.

Faithful port of the verified reference pipeline
(results experiment `export/torch_reference.py`, task T4), with torch FFT
replaced by numpy FFT (same convention: unnormalized forward, 1/n inverse).
The numpy-vs-torch FFT difference sits at the established f32 floor
(~1.3e-7 relative, T20 pre-flight) and does not change any acceptance number.

Mirrors the C++ reference exactly:
  - stft.h compute_stft: center reflect-pad (endpoint excluded), periodic
    Hann, unnormalized rfft.
  - stft.h compute_istft: per-frame irfft, overlap-add with window^2
    normalization (wsum > 1e-8), crop by PAD.
  - inference.cpp PrepareModelInput / PostProcessAndISTFT row layout:
    per bin k, rows 4k..4k+3 = [re_L, im_L, re_R, im_R] (1025 bins, ascending).
"""

from __future__ import annotations

import numpy as np

from .contract import HOP, N_FFT, N_FREQ, PAD, WIN

__all__ = [
    "hann_periodic",
    "cplus_reflect_pad",
    "stft_center",
    "istft_center",
    "pack_model_input",
    "mask_stereo",
]

_WIN_CACHE: dict[int, np.ndarray] = {}


def hann_periodic(n: int) -> np.ndarray:
    """C++ stft::hann_window(size, periodic=true): divisor = size."""
    i = np.arange(n, dtype=np.float64)
    return (0.5 * (1.0 - np.cos(2.0 * np.pi * i / n))).astype(np.float32)


def get_window(n: int) -> np.ndarray:
    """Cached 2048-pt periodic Hann (the STFT window)."""
    w = _WIN_CACHE.get(n)
    if w is None:
        w = _WIN_CACHE[n] = hann_periodic(n)
    return w


def cplus_reflect_pad(x: np.ndarray, pad: int) -> np.ndarray:
    """Center padding of compute_stft: reflect, endpoint excluded.

    left[i]  = x[clamp(pad - i)], right[i] = x[clamp(n - 2 - i)].
    Identical to np.pad(x, pad, mode="reflect") for n > pad.
    """
    n = x.size
    li = np.clip(pad - np.arange(pad), 0, n - 1)
    ri = np.clip(n - 2 - np.arange(pad), 0, n - 1)
    return np.concatenate([x[li], x, x[ri]]).astype(np.float32)


def stft_center(x: np.ndarray) -> np.ndarray:
    """(samples,) f32 -> (N_FREQ, T) c64, unnormalized (stft_normalized=false).

    T = 1 + (n + 2*PAD - N_FFT) // HOP. For a full 588800-sample chunk: 1151.
    """
    xp = cplus_reflect_pad(x, PAD)
    T = 1 + (xp.size - N_FFT) // HOP  # C++ integer division
    idx = np.arange(T)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = xp[idx].astype(np.float32)  # (T, N_FFT)
    spec = np.fft.rfft(frames * get_window(WIN)[None, :], n=N_FFT)  # (T, 1025) c64
    return np.ascontiguousarray(spec.T)  # (N_FREQ, T) c64


def istft_center(S: np.ndarray, chunk_len: int) -> np.ndarray:
    """(N_FREQ, T) c64 -> (chunk_len,) f32.

    C++ compute_istft order: per-frame irfft (1/n normalized), overlap-add
    y += frame*w, wsum += w^2, y /= wsum where wsum > 1e-8, then
    out[i] = y[PAD + i] with zeros once out of range.
    """
    T = S.shape[1]
    spec = np.ascontiguousarray(S.T)  # (T, N_FREQ)
    frames = np.fft.irfft(spec, n=N_FFT)  # (T, N_FFT) f32
    w = get_window(WIN)
    expected_len = N_FFT + HOP * (T - 1)
    y = np.zeros(expected_len, dtype=np.float32)
    wsum = np.zeros(expected_len, dtype=np.float32)
    w2 = w * w  # f32, as in the C++ (window_padded[i] * window_padded[i])
    for t in range(T):
        s = t * HOP
        y[s : s + N_FFT] += frames[t] * w
        wsum[s : s + N_FFT] += w2
    np.divide(y, wsum, out=y, where=wsum > 1e-8)
    out = np.zeros(expected_len, dtype=np.float32)
    lim = expected_len - PAD
    out[:lim] = y[PAD : PAD + lim]
    return out[:chunk_len]


def pack_model_input(SL: np.ndarray, SR: np.ndarray) -> np.ndarray:
    """(N_FREQ, T) c64 x2 -> (4100, T) f32.

    Rows per bin k ascending: 4k=re_L, 4k+1=im_L, 4k+2=re_R, 4k+3=im_R
    (PrepareModelInput with freq_indices = arange(2050)).
    """
    T = SL.shape[1]
    x = np.empty((4 * N_FREQ, T), dtype=np.float32)
    x[0::4] = SL.real
    x[1::4] = SL.imag
    x[2::4] = SR.real
    x[3::4] = SR.imag
    return x


def mask_stereo(m: np.ndarray, s: int) -> np.ndarray:
    """(4100, S, T) f32 -> (2, N_FREQ, T) c64 masks for stem s.

    Row r -> bin = r // 4, ch = (r // 2) % 2, re if r even else im
    (PostProcessAndISTFT scatter).
    """
    ML = m[0::4, s, :] + 1j * m[1::4, s, :]
    MR = m[2::4, s, :] + 1j * m[3::4, s, :]
    return np.stack([ML, MR])  # (2, N_FREQ, T) c64
