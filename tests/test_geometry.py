"""Geometry, TDOA sign/units, physical bounds, LS correctness, degenerate geometry, angle errors."""
import math

import numpy as np
import pytest

from ssl_doa import geometry as g


def test_pair_order_spacings_and_gram_matrix():
    assert g.PAIRS == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    np.testing.assert_allclose(g.pair_spacings(), [0.08, 0.08 * 2**0.5, 0.08, 0.08, 0.08 * 2**0.5, 0.08], atol=1e-15)
    A = g.pair_matrix()
    np.testing.assert_allclose(A.T @ A, 0.0256 * np.eye(2), atol=1e-15)
    sv = np.linalg.svd(A, compute_uv=False)
    np.testing.assert_allclose(sv, [0.16, 0.16], atol=1e-15)
    np.testing.assert_allclose(g.MIC_XY.mean(axis=0), [0, 0], atol=1e-15)


def test_max_delays_match_milestone_0b():
    L = g.max_tdoa_s() * g.FS
    np.testing.assert_allclose(L[[0, 2, 3, 5]], 3.7317784256559765, rtol=1e-12)
    np.testing.assert_allclose(L[[1, 4]], 5.277531666, rtol=1e-9)
    np.testing.assert_allclose(g.max_tdoa_s()[0] * 1e6, 233.23615, rtol=1e-7)
    # conservative spatial-aliasing limit of the diagonal pair c/(2d)
    assert abs(343.0 / (2 * 0.08 * 2**0.5) - 1515.86016) < 1e-4


@pytest.mark.parametrize("az,pair,expected_us", [
    (0.0, (0, 1), +233.189),   # positive: M1 farther, receives later
    (0.0, (1, 0), -233.189),   # negative (antisymmetry)
    (0.0, (0, 3), 0.0),        # zero: M1, M4 equidistant
    (45.0, (0, 2), 0.0),       # zero: diagonal at broadside
])
def test_tdoa_sign_examples(az, pair, expected_us):
    s = 2.0 * g.unit_vector(az)
    tau = g.exact_tdoa(s, g.MIC_XY, pairs=(pair,))[0]
    assert abs(tau * 1e6 - expected_us) < 1e-3


def test_antisymmetry_additivity_and_farfield_consistency(rng):
    for _ in range(50):
        s = rng.uniform(-3, 3, 2)
        t = g.arrival_times(s, g.MIC_XY)
        t12, t23, t13 = t[0] - t[1], t[1] - t[2], t[0] - t[2]
        assert abs(t13 - (t12 + t23)) < 1e-15
    # far field: exact TDOA converges to plane-wave model as r -> infinity
    az = 37.0
    far = g.exact_tdoa(1e6 * g.unit_vector(az), g.MIC_XY)
    np.testing.assert_allclose(far, g.farfield_tdoa(az), atol=1e-12)


def test_physical_bound_holds_for_random_sources(rng):
    bound = g.max_tdoa_s()
    for _ in range(10000):
        s = rng.uniform(-5, 5, 2)
        if np.min(np.linalg.norm(g.MIC_XY - s, axis=1)) < 1e-3:
            continue
        assert np.all(np.abs(g.exact_tdoa(s, g.MIC_XY)) <= bound * (1 + 1e-12))


def test_ls_recovers_plane_wave_azimuth_exactly():
    ls = g.LeastSquaresDirection()
    for az in np.arange(0, 360, 7.5):
        sol = ls.solve(g.farfield_tdoa(az))
        assert sol["valid"]
        assert g.circular_error_deg(sol["azimuth_deg"], az) < 1e-9
        assert abs(sol["u_norm"] - 1) < 1e-12


def test_oracle_bias_with_exact_spherical_tdoa():
    ls = g.LeastSquaresDirection()
    worst = max(g.circular_error_deg(ls.solve(g.exact_tdoa(1.5 * g.unit_vector(az), g.MIC_XY))["azimuth_deg"], az)
                for az in np.arange(0, 360, 0.5))
    assert 0.009 < worst < 0.011  # Milestone 0B / ChatGPT: ~0.01018 deg at 1.5 m


def test_undefined_direction_is_invalid_not_zero_degrees():
    ls = g.LeastSquaresDirection()
    sol = ls.solve(np.zeros(6))
    assert not sol["valid"] and math.isnan(sol["azimuth_deg"]) and "undefined_direction" in sol["flags"]
    sol = ls.solve(np.full(6, np.nan))
    assert not sol["valid"] and "nonfinite_tdoa" in sol["flags"]


def test_degenerate_geometry_rejected():
    collinear = np.array([[-0.06, 0], [-0.02, 0], [0.02, 0], [0.06, 0]])
    with pytest.raises(ValueError, match="degenerate"):
        g.LeastSquaresDirection(collinear)


@pytest.mark.parametrize("a,b,e", [(359, 1, 2), (0, 180, 180), (90, 270, 180), (10, 10, 0), (-5, 5, 10), (720.5, 0, 0.5)])
def test_circular_error(a, b, e):
    assert abs(g.circular_error_deg(a, b) - e) < 1e-12


def test_world_positions_preserve_distances():
    W = g.array_world_positions([3.0, 2.0, 1.4], 73.0)
    np.testing.assert_allclose(np.linalg.norm(W[0] - W[1]), 0.08, atol=1e-15)
    np.testing.assert_allclose(W.mean(axis=0), [3.0, 2.0, 1.4], atol=1e-15)
