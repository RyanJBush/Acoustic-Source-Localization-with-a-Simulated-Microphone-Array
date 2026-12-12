"""Source generation, seed namespaces, in-band energy (Parseval) and exact SNR scaling."""
import numpy as np

from ssl_doa import signals as S


def test_bandenergy_bins_and_parseval(rng):
    be = S.BandEnergy()
    assert be.k.size == 1126 and be.k[0] == 308 and be.k[-1] == 1433
    x = rng.standard_normal((4, 8000))
    full = S.BandEnergy(band=(0.0, 8000.0))
    np.testing.assert_allclose(full.energy(x), np.sum(x**2, axis=1), rtol=1e-12)


def test_inband_energy_matches_independent_two_sided_sum(rng):
    be = S.BandEnergy()
    x = rng.standard_normal(8000)
    X = np.fft.fft(x, 16384)
    f = np.fft.fftfreq(16384, 1 / 16000)
    ref = np.sum(np.abs(X[(np.abs(f) >= 300) & (np.abs(f) <= 1400)]) ** 2) / 16384
    np.testing.assert_allclose(be.energy(x), ref, rtol=1e-12)


def test_snr_scaling_exact_and_independently_recomputed(rng):
    be = S.BandEnergy()
    clean = rng.standard_normal((4, 8000)) * [[1.0], [0.8], [1.2], [0.9]]
    for snr in [20, 10, 0, -5]:
        noisy, info = S.mix_at_inband_snr(clean, rng.standard_normal((4, 8000)), snr, be)
        noise = noisy - clean
        # independent recomputation via two-sided FFT
        f = np.fft.fftfreq(16384, 1 / 16000)
        m = (np.abs(f) >= 300) & (np.abs(f) <= 1400)
        e = lambda y: np.sum(np.abs(np.fft.fft(y, 16384, axis=-1)[:, m]) ** 2)
        realized = 10 * np.log10(e(clean) / e(noise))
        assert abs(realized - snr) < 1e-9          # 0.05 dB tolerance is the provisional requirement
        assert abs(info["snr_realized_inband_db"] - snr) < 1e-9
        assert len(info["snr_inband_per_mic_db"]) == 4


def test_fullband_differs_from_inband_for_white_noise():
    """White noise: ~1100/8000 of its power is in band, so full-band SNR is lower; no fixed conversion."""
    r = S.make_rng(1, "dev", "source", 0)
    src = S.make_source("flat", 8000, 16000, r)
    clean = np.stack([src] * 4)
    _, info = S.mix_at_inband_snr(clean, S.make_rng(1, "dev", "noise", 0).standard_normal((4, 8000)), 10, S.BandEnergy())
    diff = info["snr_realized_inband_db"] - info["snr_realized_fullband_db"]
    assert 3.5 < diff < 5.5  # flat 200-3000 Hz source: ideal ~4.56 dB (ChatGPT), measured not assumed


def test_seed_namespaces_independent_and_reproducible():
    a = S.make_rng(7, "dev", "source", 0, 1).standard_normal(5)
    b = S.make_rng(7, "dev", "source", 0, 1).standard_normal(5)
    np.testing.assert_array_equal(a, b)
    others = [S.make_rng(7, "dev", "noise", 0, 1), S.make_rng(7, "val", "source", 0, 1),
              S.make_rng(7, "dev", "source", 1, 0), S.make_rng(8, "dev", "source", 0, 1)]
    for o in others:
        assert not np.allclose(o.standard_normal(5), a)


def test_source_spectra(rng):
    fs, n = 16000, 48000
    for kind, slope in [("flat", 0.0), ("colored", -3.0)]:
        x = S.make_source(kind, n, fs, rng)
        assert abs(np.mean(x**2) - 1) < 1e-12
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(n, 1 / fs)
        assert P[(f < 199) | (f > 3001)].sum() < 1e-20 * P.sum()
        o1 = P[(f >= 400) & (f < 800)].mean()
        o2 = P[(f >= 800) & (f < 1600)].mean()
        assert abs(10 * np.log10(o2 / o1) - slope) < 0.6
    for kind in S.DIAGNOSTIC_KINDS:
        x = S.make_source(kind, n, fs, rng)
        assert np.all(np.isfinite(x)) and abs(np.mean(x**2) - 1) < 1e-12
