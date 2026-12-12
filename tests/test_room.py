"""pyroomacoustics timing/amplitude alignment against analytical models (low order, fast)."""
import numpy as np
import pytest

from ssl_doa import freefield as F, geometry as g, room as R, signals as S

pytestmark = pytest.mark.room
FS = 16000
DIMS = (6.0, 5.0, 3.0)


def band_response(h, gd, f):
    """Frequency response of an RIR in physical time (global delay removed)."""
    n = np.arange(h.size) - gd
    return np.exp(-2j * np.pi * np.outer(f, n) / FS) @ h


def test_constants_and_global_delay():
    gd = R.configure()
    import pyroomacoustics as pra
    assert gd == 40 and pra.constants.get("c") == 343.0 and pra.constants.get("rir_hpf_enable") is False


def test_anechoic_direct_path_timing_and_amplitude():
    mic = np.array([[4.0, 2.5, 1.4]]); src = np.array([[2.0, 2.2, 1.4]])
    out = R.compute_rirs(R.RoomSpec(DIMS, 0.5, 0), mic, src)
    h, gd = out["rirs"][0][0], out["global_delay"]
    r = float(np.linalg.norm(src[0] - mic[0]))
    f = np.linspace(300, 1400, 200)
    H = band_response(h, gd, f)
    ref = np.exp(-2j * np.pi * f * r / 343.0) / r            # pra convention: amplitude 1/r
    assert np.max(np.abs(H - ref)) / np.max(np.abs(ref)) < 2e-3
    # group delay in band = r*fs/c (physical) to within 0.01 sample
    phase = np.unwrap(np.angle(H * np.exp(2j * np.pi * f * 0)))
    gdelay = -np.polyfit(2 * np.pi * f / FS, phase, 1)[0]
    assert abs(gdelay - r * FS / 343.0) < 0.01


def test_first_order_reflections_match_image_model():
    e = 0.36
    mic = np.array([[4.0, 2.5, 1.2]]); src = np.array([[2.0, 2.1, 1.2]])
    out = R.compute_rirs(R.RoomSpec(DIMS, e, 1), mic, src)
    h, gd = out["rirs"][0][0], out["global_delay"]
    s, m = src[0], mic[0]
    images = [s.copy()]
    for ax in range(3):
        for wall in (0.0, DIMS[ax]):
            im = s.copy(); im[ax] = 2 * wall - s[ax]; images.append(im)
    f = np.linspace(300, 1400, 200)
    ref = np.zeros(f.size, complex)
    for k, im in enumerate(images):
        d = np.linalg.norm(im - m)
        a = 1.0 if k == 0 else np.sqrt(1 - e)
        ref += a / d * np.exp(-2j * np.pi * f * d / 343.0)
    H = band_response(h, gd, f)
    assert np.max(np.abs(H - ref)) / np.max(np.abs(ref)) < 5e-3
    # time domain: each first-order arrival is a local maximum within +-1 sample of r/c*fs + gd
    for im in images[1:]:
        idx = int(round(np.linalg.norm(im - m) / 343.0 * FS)) + gd
        seg = np.abs(h[idx - 1: idx + 2])
        assert seg.max() >= 0.5 * np.sqrt(1 - e) / np.linalg.norm(im - m)


def test_room_anechoic_observation_matches_analytical_simulator():
    lay = F.Layout()
    mics = g.array_world_positions([3.0, 2.5, 1.4], 20.0)
    s_xyz = np.r_[np.array([3.0, 2.5]) + 1.8 * g.unit_vector(140.0), 1.4]
    src = S.make_source("flat", lay.n_total, FS, S.make_rng(4, "dev", "diagnostic", 4))
    out = R.compute_rirs(R.RoomSpec(DIMS, 0.5, 0), mics, s_xyz[None])
    y_room = R.room_observation(src, out["rirs"][0], lay, out["global_delay"])
    y_ff, _ = F.simulate_freefield(src, s_xyz, mics, lay)
    be = S.BandEnergy()
    rel = be.energy(y_room - 4 * np.pi * y_ff).sum() / be.energy(4 * np.pi * y_ff).sum()
    assert rel < 1e-5, rel   # in-band relative energy error (amplitude ~3e-3)


def test_rir_is_deterministic():
    mic = np.array([[4.0, 2.5, 1.4], [4.08, 2.5, 1.4]]); src = np.array([[2.0, 2.2, 1.4]])
    a = R.compute_rirs(R.RoomSpec(DIMS, 0.3, 6), mic, src)["rirs"][0]
    b = R.compute_rirs(R.RoomSpec(DIMS, 0.3, 6), mic, src)["rirs"][0]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_first_missing_reflection_geometry():
    # order-1 earliest image for this layout is the nearest wall reflection
    d1 = R.min_image_distance(DIMS, np.array([2.0, 2.1, 1.2]), np.array([4.0, 2.5, 1.2]), 1)
    floor = np.linalg.norm(np.array([2.0, 2.1, -1.2]) - np.array([4.0, 2.5, 1.2]))
    assert abs(d1 - floor) < 1e-12
    assert R.min_image_distance(DIMS, [2, 2.1, 1.2], [4, 2.5, 1.2], 0) == pytest.approx(np.hypot(2.0, 0.4))


def test_schroeder_t30_on_synthetic_exponential():
    rt = 0.4
    t = np.arange(int(1.2 * FS)) / FS
    h = np.random.default_rng(0).standard_normal(t.size) * 10 ** (-3 * t / rt)  # 60 dB/rt60 energy decay
    d = R.schroeder_t30(np.r_[np.zeros(40), h], FS, 40, 0.0)
    assert d["valid"] and abs(d["rt60_s"] / rt - 1) < 0.03


def test_steady_state_guard():
    lay = F.Layout()
    with pytest.raises(ValueError, match="pre-roll"):
        R.room_observation(np.zeros(lay.n_total), [np.zeros(lay.n_start + 1)], lay, 40)


def test_absorption_calibration_reaches_measured_t30_without_truncation():
    dims = (4.0, 3.5, 2.8)
    mics = g.array_world_positions([2.0, 1.75, 1.3], 10.0)
    src = np.array([[3.2, 2.4, 1.3]])
    rc = R.simulate_room_condition(dims, 0.15, mics, src, max_order_cap=72, calibrate=True)
    assert rc["calibration_converged"] and rc["summary"]["n_truncated"] == 0
    assert abs(rc["summary"]["median_s"] / 0.15 - 1) <= 0.05 and rc["summary"]["pass"]
    with pytest.raises(R.OrderGateError):
        R.simulate_room_condition(dims, 0.15, mics, src, max_order_cap=5, calibrate=True)


def test_start_order_is_used_and_truncation_escalates():
    dims = (6.0, 5.0, 3.0)
    mics = g.array_world_positions([3.0, 2.5, 1.4], 0.0)
    src = np.array([[4.732, 3.5, 1.4]])
    ok = R.simulate_room_condition(dims, 0.25, mics, src, max_order_cap=60, start_order=25)
    assert ok["spec"].max_order == 25 and ok["summary"]["n_truncated"] == 0      # pilot: 25 is untruncated
    esc = R.simulate_room_condition(dims, 0.25, mics, src, max_order_cap=60, start_order=17)
    assert esc["order_history"][0]["n_truncated"] > 0 and esc["spec"].max_order > 17  # pilot: 17 truncated
