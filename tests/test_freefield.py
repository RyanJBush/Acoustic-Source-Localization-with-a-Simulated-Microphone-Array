"""FFT fractional delay vs an independent windowed-sinc FIR; integer shifts; no wrap; amplitudes."""
import numpy as np
from scipy import signal as sps

from ssl_doa import freefield as F, geometry as g, signals as S


def fir_fractional_delay(x, D, half=200, beta=8.0):
    """Independent reference: Kaiser-windowed sinc FIR for total delay D (samples)."""
    n0 = int(np.floor(D))
    k = np.arange(n0 - half, n0 + half + 1)
    h = np.sinc(k - D) * np.kaiser(2 * half + 1, beta)
    y = np.convolve(x, h)  # y[n + (n0-half)] corresponds to output index n
    out = np.zeros_like(x)
    off = n0 - half
    if off >= 0:
        out[off:] = y[: x.size - off]
    else:
        out[:] = y[-off: -off + x.size]
    return out


def test_fft_delay_matches_independent_fir_in_band():
    x = S.make_source("flat", 16384, 16000, S.make_rng(3, "dev", "diagnostic", 0))
    x = F.taper(x, 256)
    delays = np.array([0.0, 3.0, 3.37, 5.2775, 100.81, 117.25])
    Y = F.fft_fractional_delay(x, delays)
    be = S.BandEnergy(band=(300.0, 1400.0))
    sl = slice(4000, 12000)
    for d, y in zip(delays, Y):
        ref = fir_fractional_delay(x, d)
        err = be.energy((y - ref)[sl]) / be.energy(ref[sl])
        assert err < 1e-6, (d, err)  # relative in-band energy error (amplitude ~1e-3 or better)


def test_integer_delay_is_exact():
    x = np.random.default_rng(0).standard_normal(4096)
    y = F.fft_fractional_delay(x, [7.0])[0]
    np.testing.assert_allclose(y[7:], x[:-7], atol=1e-10)
    np.testing.assert_allclose(y[:7], 0, atol=1e-10)


def test_no_circular_wrap_of_delayed_tail():
    x = np.zeros(8192)
    x[-300:] = sps.windows.hann(300) * np.sin(2 * np.pi * 0.06 * np.arange(300))
    y = F.fft_fractional_delay(x, [117.25])[0]
    assert np.max(np.abs(y[:2000])) < 1e-6 * np.max(np.abs(x))


def test_freefield_simulation_amplitude_and_timing():
    lay = F.Layout()
    src = S.make_source("flat", lay.n_total, lay.fs, S.make_rng(5, "dev", "source", 0))
    mics = g.array_world_positions([0, 0, 1.4], 0.0)
    s_xyz = np.array([2.0 * np.cos(0.3), 2.0 * np.sin(0.3), 1.4])
    crop, meta = F.simulate_freefield(src, s_xyz, mics, lay)
    r = np.array(meta["distance_m"])
    np.testing.assert_allclose(np.array(meta["amplitude"]) * 4 * np.pi * r, 1.0)
    # crop of mic i equals the source delayed by exact t_i, scaled by 1/(4 pi r_i)
    for i in range(4):
        ref = fir_fractional_delay(F.taper(src, lay.taper), meta["arrival_s"][i] * lay.fs) / (4 * np.pi * r[i])
        ref = ref[lay.n_start: lay.n_start + lay.n_obs]
        assert np.max(np.abs(crop[i] - ref)) < 1e-3 * np.max(np.abs(ref))
