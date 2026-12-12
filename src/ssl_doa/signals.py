"""Seeded source and sensor-noise generation, and in-band SNR measurement/scaling.

Seed namespaces: every random stream is drawn from
``SeedSequence(entropy=root_seed, spawn_key=(split_code, namespace_code, *keys))`` so that the
room, direction, source-waveform, source-type and noise streams are independent and
reproducible, and different splits can never share a stream.

In-band energy (used for SNR) is computed with the SAME front end as the estimators:
the observation crop (length N) is zero-padded to nfft and transformed with rfft; the energy in
band bins K is (1/nfft) * sum_{k in K} w_k |X_k|^2, with one-sided weights w_k = 2 except at DC
and Nyquist (w = 1).  Summed over all bins this equals sum_n x[n]^2 (Parseval), which is tested.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

SPLITS = {"dev": 0, "val": 1, "heldout": 2}
NAMESPACES = {"room": 0, "direction": 1, "source": 2, "noise": 3, "source_type": 4, "diagnostic": 5}

SOURCE_BAND = (200.0, 3000.0)  # generation band: covers 300-1400 Hz and a 300-3000 Hz sensitivity band
SOURCE_KINDS = ("flat", "colored")  # primary broadband sources
DIAGNOSTIC_KINDS = ("chirp", "pulses", "narrowband")


def seed_sequence(root_seed: int, split: str, namespace: str, *keys: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=int(root_seed),
                                  spawn_key=(SPLITS[split], NAMESPACES[namespace], *map(int, keys)))


def make_rng(root_seed: int, split: str, namespace: str, *keys: int) -> np.random.Generator:
    return np.random.default_rng(seed_sequence(root_seed, split, namespace, *keys))


def _unit_rms(x: np.ndarray) -> np.ndarray:
    r = math.sqrt(float(np.mean(x * x)))
    if r == 0.0:
        raise ValueError("zero-power signal")
    return x / r


def bandlimited_noise(n: int, fs: float, rng: np.random.Generator, band=SOURCE_BAND,
                      power_tilt_db_per_octave: float = 0.0) -> np.ndarray:
    """Gaussian noise band-limited to [lo, hi] by an rfft brick-wall mask; optional spectral tilt.

    'colored' sources use a -3 dB/octave power tilt (pink-like) inside the band.
    Output is scaled to unit RMS.
    """
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    g = np.zeros_like(f)
    m = (f >= band[0]) & (f <= band[1])
    beta = power_tilt_db_per_octave / (10.0 * math.log10(2.0))  # power ~ f^beta
    g[m] = (f[m] / band[0]) ** (beta / 2.0)
    return _unit_rms(np.fft.irfft(X * g, n))


def diagnostic_signal(kind: str, n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    """Bounded correctness / failure-mode diagnostics (not used in the primary endpoint)."""
    t = np.arange(n) / fs
    if kind == "chirp":  # repeating linear chirp 300->3000 Hz, period 0.125 s, random start phase
        period = 0.125
        tt = np.mod(t + rng.uniform(0, period), period)
        x = sps.chirp(tt, f0=300.0, t1=period, f1=3000.0, method="linear")
    elif kind == "pulses":  # Gaussian-modulated 1 kHz pulses every ~0.1 s with jitter
        x = np.zeros(n)
        centers = np.arange(0.05, n / fs, 0.1) + rng.uniform(-0.01, 0.01, size=len(np.arange(0.05, n / fs, 0.1)))
        for tc in centers:
            x += sps.gausspulse(t - tc, fc=1000.0, bw=0.5)
    elif kind == "narrowband":  # 1 kHz tone, random phase (spatially ambiguous by design for diagonal pairs)
        x = np.cos(2 * np.pi * 1000.0 * t + rng.uniform(0, 2 * np.pi))
    else:
        raise ValueError(kind)
    return _unit_rms(x)


def make_source(kind: str, n: int, fs: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "flat":
        return bandlimited_noise(n, fs, rng, SOURCE_BAND, 0.0)
    if kind == "colored":
        return bandlimited_noise(n, fs, rng, SOURCE_BAND, -3.0)
    return diagnostic_signal(kind, n, fs, rng)


class BandEnergy:
    """One-sided rfft energy in a band, consistent with the estimator front end."""

    def __init__(self, fs: float = 16000, nfft: int = 16384, band=(300.0, 1400.0)):
        self.fs, self.nfft, self.band = fs, nfft, band
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
        self.k = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
        w = np.full(f.size, 2.0)
        w[0] = 1.0
        if nfft % 2 == 0:
            w[-1] = 1.0
        self.w = w[self.k]

    def energy(self, x: np.ndarray) -> np.ndarray:
        """Energy per channel of the (zero-padded) crop within the band; x shape (..., N), N <= nfft."""
        if x.shape[-1] > self.nfft:
            raise ValueError("crop longer than nfft")
        X = np.fft.rfft(x, self.nfft, axis=-1)[..., self.k]
        return (self.w * (X.real ** 2 + X.imag ** 2)).sum(axis=-1) / self.nfft


def mix_at_inband_snr(clean: np.ndarray, noise_unit: np.ndarray, snr_db: float, be: BandEnergy):
    """Scale broadband white noise so aggregate array-wide IN-BAND SNR equals snr_db exactly.

    SNR_inband = sum_m E_band(clean_m) / sum_m E_band(g * noise_m); E_band is quadratic in g, so
    g = sqrt(S / (N * 10^(snr/10))) is exact up to floating point.  Returns (noisy, info).
    """
    S_m = be.energy(clean)
    N_m = be.energy(noise_unit)
    S, N = float(S_m.sum()), float(N_m.sum())
    if not (S > 0 and N > 0):
        raise ValueError("cannot set SNR with zero in-band signal or noise energy")
    g = math.sqrt(S / (N * 10.0 ** (snr_db / 10.0)))
    noise = g * noise_unit
    noisy = clean + noise
    # Independent re-measurement on the scaled noise (not reusing N_m * g^2).
    Nm_real = be.energy(noise)
    full_S_m = np.sum(clean ** 2, axis=-1)
    full_N_m = np.sum(noise ** 2, axis=-1)
    nobs = clean.shape[-1]
    info = {
        "snr_target_inband_db": float(snr_db),
        "snr_realized_inband_db": float(10 * np.log10(S / Nm_real.sum())),
        "snr_realized_fullband_db": float(10 * np.log10(full_S_m.sum() / full_N_m.sum())),
        "snr_inband_per_mic_db": (10 * np.log10(S_m / Nm_real)).tolist(),
        "snr_fullband_per_mic_db": (10 * np.log10(full_S_m / full_N_m)).tolist(),
        "signal_power_inband": (S_m / nobs).tolist(),
        "signal_power_fullband": (full_S_m / nobs).tolist(),
        "noise_power_inband": (Nm_real / nobs).tolist(),
        "noise_power_fullband": (full_N_m / nobs).tolist(),
        "noise_gain": g,
    }
    return noisy, info
