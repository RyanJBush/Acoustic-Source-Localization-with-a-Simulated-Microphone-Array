"""Transparent analytical free-field simulator (exact spherical propagation).

Model for microphone i (point source, homogeneous medium, no reflections):
    y_i(t) = s(t - r_i / c) / (4 pi r_i),     r_i = ||s - m_i||
i.e. the free-space Green's function with spherical spreading.  (pyroomacoustics' image-source
direct path uses att/dist, i.e. 1/r without 4 pi -- a constant scale that does not affect TDOA or
SNR-normalised observations; see tests/test_room.py.)

Fractional delays are applied exactly for the band-limited buffer in the frequency domain
(phase ramp exp(-j 2 pi f d)) after zero-padding by >= max delay + guard, so the delayed tail
lands in padding instead of wrapping.  The source buffer is raised-cosine tapered at both ends,
and the observation is cropped far from both ends (layout below), so no onset or edge cue is
inside the crop.  Validated against an independent windowed-sinc FIR in tests/test_freefield.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from .geometry import C_NOMINAL, arrival_times


@dataclass(frozen=True)
class Layout:
    """Sample layout of one simulated observation (shared by free-field and room simulation)."""
    fs: int = 16000
    n_total: int = 48000   # source buffer length (3.0 s)
    n_start: int = 32000   # crop start in physical time (2.0 s pre-roll >= RIR length, checked)
    n_obs: int = 8000      # 0.5 s observation
    taper: int = 256       # raised-cosine taper length at both buffer ends

    def __post_init__(self):
        if self.n_start + self.n_obs > self.n_total:
            raise ValueError("crop exceeds buffer")


def taper(x: np.ndarray, n_taper: int) -> np.ndarray:
    y = x.copy()
    if n_taper > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n_taper) + 0.5) / n_taper)
        y[:n_taper] *= w
        y[-n_taper:] *= w[::-1]
    return y


def fft_fractional_delay(x: np.ndarray, delays_samples: np.ndarray, guard: int = 1024) -> np.ndarray:
    """Delay a 1-D signal by each (non-negative, possibly fractional) delay; returns (M, len(x))."""
    d = np.asarray(delays_samples, float)
    if np.any(d < 0):
        raise ValueError("delays must be non-negative")
    L = x.size
    nfft = sfft.next_fast_len(L + int(np.ceil(d.max())) + guard, real=True)
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft)  # cycles/sample
    Y = X[None, :] * np.exp(-2j * np.pi * f[None, :] * d[:, None])
    if nfft % 2 == 0:
        # A real signal's Nyquist component cannot carry a fractional phase; keep its real projection
        # X_N cos(pi d) (exact for integer d; irrelevant for our band-limited sources).
        Y[:, -1] = X[-1].real * np.cos(np.pi * d)
    return np.fft.irfft(Y, nfft, axis=-1)[:, :L]


def simulate_freefield(source: np.ndarray, src_xyz, mic_xyz, layout: Layout, c: float = C_NOMINAL):
    """Return (clean crop (M, n_obs), metadata). Physical time 0 = source sample 0."""
    if source.size != layout.n_total:
        raise ValueError("source length must equal layout.n_total")
    t = arrival_times(src_xyz, mic_xyz, c)
    r = t * c
    s = taper(source, layout.taper)
    y = fft_fractional_delay(s, t * layout.fs) / (4 * np.pi * r)[:, None]
    crop = y[:, layout.n_start:layout.n_start + layout.n_obs]
    return crop, {"arrival_s": t.tolist(), "distance_m": r.tolist(), "amplitude": (1 / (4 * np.pi * r)).tolist()}
