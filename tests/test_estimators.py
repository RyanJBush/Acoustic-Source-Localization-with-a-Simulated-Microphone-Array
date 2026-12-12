"""Correlation indexing, constrained lag search, PHAT stability, SRP correctness and invalid handling."""
import numpy as np
import pytest
from scipy import signal as sps

from ssl_doa import freefield as F, geometry as g, signals as S
from ssl_doa.estimators import ConstrainedPairDelay, Localizer, SRPPHAT, phat_weight


def plane_wave_phi(fe, az, pairs=g.PAIRS, unit=True):
    """Noise-free cross-spectra of a plane wave from azimuth az: Phi_p = exp(-j 2 pi f tau_p)."""
    tau = g.farfield_tdoa(az)
    return np.exp(-2j * np.pi * np.outer(tau, fe.f))


def test_fft_correlation_equals_direct_linear_correlation_unmasked(rng):
    n, nfft = 8000, 16384
    xi, xj = rng.standard_normal(n), rng.standard_normal(n)
    r_fft = np.fft.irfft(np.fft.rfft(xi, nfft) * np.conj(np.fft.rfft(xj, nfft)), nfft)
    r_dir = sps.correlate(xi, xj, mode="full", method="direct")
    lags = sps.correlation_lags(n, n, mode="full")
    # every linear lag -(n-1)..(n-1) must match: no circular aliasing with nfft >= 2n-1
    np.testing.assert_allclose(r_fft[lags % nfft], r_dir, rtol=0, atol=1e-9 * np.abs(r_dir).max())
    # lags that do not exist linearly are exactly zero in the FFT result
    assert np.max(np.abs(r_fft[n:nfft - n + 1])) < 1e-9 * np.abs(r_dir).max()


def test_band_correlation_equals_independently_masked_circular_correlation(loc, rng):
    fe = loc.fe
    x = rng.standard_normal((2, 8000))
    X = np.fft.rfft(x, fe.nfft, axis=-1)
    mask = np.zeros(X.shape[1]); mask[fe.k] = 1.0
    a, b = np.fft.irfft(X * mask, fe.nfft, axis=-1)        # each channel band-passed independently
    phi = X[0, fe.k] * np.conj(X[1, fe.k])
    d = loc.delay
    r_ours = (d.E[0] @ phi).real * 2 / fe.nfft             # one-sided -> two-sided scaling
    r_dir = np.array([np.dot(np.roll(a, -int(k)), b) for k in d.lags[0]])  # direct circular sum
    np.testing.assert_allclose(r_ours, r_dir, rtol=1e-9, atol=1e-9 * np.abs(r_dir).max())


@pytest.mark.parametrize("method", ["cc", "gcc"])
def test_correlation_lag_sign(loc, method):
    lay = F.Layout()
    src = S.make_source("flat", lay.n_total, 16000, S.make_rng(1, "dev", "diagnostic", 1))
    Y = F.fft_fractional_delay(src, [3.0, 0.0, 0.0, 0.0])[:, lay.n_start:lay.n_start + lay.n_obs]
    est = loc.estimate(method, Y)
    assert abs(est.tdoa_s[0] * 16000 - 3.0) < 0.02       # pair (M1,M2): M1 delayed -> positive
    assert abs(est.tdoa_s[2] * 16000 - 3.0) < 0.02       # pair (M1,M4)


@pytest.mark.parametrize("method", ["cc", "gcc"])
def test_fractional_delay_recovery_noiseless_fixture(loc, method):
    """Defined fixture: flat 200-3000 Hz source, 0.5 s crop, 2 s pre-roll, noiseless, delays across +-L."""
    lay = F.Layout()
    src = F.taper(S.make_source("flat", lay.n_total, 16000, S.make_rng(2, "dev", "diagnostic", 2)), lay.taper)
    worst = 0.0
    for d in np.linspace(-3.70, 3.70, 15):
        base = 10.0
        Y = F.fft_fractional_delay(src, [base + d, base, base, base])[:, lay.n_start:lay.n_start + lay.n_obs]
        Y[3] = F.fft_fractional_delay(src, [base - 0.6 * d])[0, lay.n_start:lay.n_start + lay.n_obs]
        est = loc.estimate(method, Y)
        worst = max(worst, abs(est.tdoa_s[0] * 16000 - d))
    assert worst < 0.02, worst


def test_infeasible_peak_is_not_reported_at_boundary():
    """Regression (ChatGPT condition 6): a higher peak OUTSIDE the feasible interval must not win."""
    fs = 16000
    f = np.fft.rfftfreq(16384, 1 / fs); f = f[(f >= 300) & (f <= 6000)]   # wide band -> narrow peaks
    d = ConstrainedPairDelay(f, fs, guard=4)                              # adjacent pair 0: L = 3.73
    tau_bad, tau_good = 6.5, -1.2
    phi = 1.0 * np.exp(-2j * np.pi * f * tau_bad / fs) + 0.7 * np.exp(-2j * np.pi * f * tau_good / fs)
    r_int = (d.E[0] @ phi).real
    assert abs(d.lags[0][np.argmax(r_int)]) > d.L[0]                     # precondition: global peak infeasible
    assert d.corr_at(phi, [d.L[0]])[0] < d.corr_at(phi, [tau_good])[0]   # precondition: boundary is not the max
    tau, diag = d.estimate_pair(0, phi)
    assert abs(tau - tau_good) < 0.02 and not diag["at_boundary"] and diag["integer_peak_infeasible"]
    # the old "argmax then clip" rule would have returned +L:
    clipped = float(np.clip(d.lags[0][np.argmax(r_int)], -d.L[0], d.L[0]))
    assert abs(clipped - d.L[0]) < 1e-12


def test_valid_near_boundary_delay_is_retained(loc):
    """True delay 3.70 samples (inside L = 3.7318): recovered, not rejected."""
    f = loc.fe.f
    phi = np.exp(-2j * np.pi * f * 3.70 / 16000)
    tau, diag = loc.delay.estimate_pair(0, phi)
    assert abs(tau - 3.70) < 0.02


def test_only_infeasible_peak_gives_flagged_boundary_maximum(loc):
    f = loc.fe.f
    phi = np.exp(-2j * np.pi * f * 5.0 / 16000)   # single peak beyond L=3.73 for an adjacent pair
    tau, diag = loc.delay.estimate_pair(0, phi)
    assert abs(tau - loc.delay.L[0]) < 1e-12 and diag["at_boundary"]   # constrained maximum, flagged


def test_phat_zero_energy_bins_and_pairs():
    phi = np.ones((6, 100), complex); phi[0, ::3] = 0; phi[5] = 0
    w = phat_weight(phi)
    assert np.all(np.isfinite(w)) and np.all(w[0, ::3] == 0) and np.all(w[5] == 0)
    np.testing.assert_allclose(np.abs(w[1]), 1 / (1 + 1e-6))


@pytest.mark.parametrize("method", ["cc", "gcc", "srp"])
def test_invalid_inputs_never_become_valid_predictions(loc, method):
    for x, flag in [(np.zeros((4, 8000)), "silence"), (np.full((4, 8000), np.nan), "nonfinite_input"),
                    (np.ones((3, 8000)), "bad_shape")]:
        e = loc.estimate(method, x)
        assert not e.valid and np.isnan(e.azimuth_deg) and flag in e.flags
    # energy only outside the processing band (DC offset): undefined, not 0 degrees
    e = loc.estimate(method, np.ones((4, 8000)))
    assert not e.valid and np.isnan(e.azimuth_deg)


def test_identical_channels_give_undefined_ls_direction(loc):
    s = S.make_source("flat", 8000, 16000, np.random.default_rng(0))
    for m in ["cc", "gcc"]:
        e = loc.estimate(m, np.stack([s] * 4))
        assert not e.valid and "undefined_direction" in e.flags


def test_srp_matches_independent_beamformer_power_reference(loc, rng):
    """Pairwise SRP == (|sum_m X~_m e^{+j2pi f t_m}|^2 - M)/2 summed over bins, with unit-modulus X~."""
    fe, srp = loc.fe, loc.srp
    Xt = np.exp(1j * rng.uniform(0, 2 * np.pi, (4, fe.f.size)))
    phi = np.stack([Xt[i] * np.conj(Xt[j]) for i, j in g.PAIRS])
    P = srp.scores(phi)
    ref = np.empty(srp.grid.size)
    for t, az in enumerate(srp.grid):
        tm = -(g.MIC_XY @ g.unit_vector(az)) / g.C_NOMINAL          # plane-wave arrival per mic
        Y = np.sum(Xt * np.exp(2j * np.pi * np.outer(tm, fe.f)), axis=0)
        ref[t] = (np.sum(np.abs(Y) ** 2) - 4 * fe.f.size) / 2
    np.testing.assert_allclose(P, ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())


@pytest.mark.parametrize("az", [0.0, 0.3, 359.6, 123.4, 180.0, 271.7])
def test_srp_steering_sign_and_circular_refinement(loc, az):
    ok, est, flags, _ = loc.srp.estimate_from_phat(plane_wave_phi(loc.fe, az))
    assert ok and 0.0 <= est < 360.0
    assert g.circular_error_deg(est, az) < 0.1, est      # wrong sign would give ~180 deg


def test_srp_flat_objective_and_tie_rules(loc):
    ok, az, flags, _ = loc.srp.estimate_from_phat(np.zeros((6, loc.fe.f.size), complex))
    assert not ok and np.isnan(az) and "flat_objective" in flags
    srp = SRPPHAT(loc.fe.f)
    ones = np.ones((6, loc.fe.f.size))
    P = np.zeros(360); P[[40, 220]] = 1.0; P[[39, 41, 219, 221]] = 0.5      # two separate exact maxima
    srp.scores = lambda phi: P
    ok, az, flags, d = srp.estimate_from_phat(ones)
    assert not ok and np.isnan(az) and "ambiguous_tie" in flags
    Q = np.zeros(360); Q[[358, 359, 0]] = 1.0; Q[[357, 1]] = 0.5             # one plateau across 0/360
    srp.scores = lambda phi: Q
    ok, az, flags, d = srp.estimate_from_phat(ones)
    assert ok and "tie_plateau" in flags and d["grid_index"] == 359 and abs(az - 359.0) < 1e-12


def test_clean_freefield_end_to_end_accuracy(loc):
    lay = F.Layout()
    mics = g.array_world_positions([0, 0, 1.4], 0.0)
    errs = {m: [] for m in ["cc", "gcc", "srp", "oracle"]}
    for k, az in enumerate(np.arange(5.0, 360.0, 30.0)):
        src = S.make_source("flat", lay.n_total, 16000, S.make_rng(9, "dev", "diagnostic", 10 + k))
        s_xyz = np.r_[2.0 * g.unit_vector(az), 1.4]
        y, _ = F.simulate_freefield(src, s_xyz, mics, lay)
        for m in ["cc", "gcc", "srp"]:
            errs[m].append(g.circular_error_deg(loc.estimate(m, y).azimuth_deg, az))
        errs["oracle"].append(g.circular_error_deg(loc.oracle(g.exact_tdoa(s_xyz, mics)).azimuth_deg, az))
    for m, e in errs.items():
        assert np.mean(e) < 0.5, (m, np.mean(e))


def test_deterministic_outputs(loc, rng):
    x = rng.standard_normal((4, 8000))
    for m in ["cc", "gcc", "srp"]:
        a, b = loc.estimate(m, x), loc.estimate(m, x)
        assert a.azimuth_deg == b.azimuth_deg
