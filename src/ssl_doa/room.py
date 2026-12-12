"""pyroomacoustics ShoeBox image-source simulation (deterministic) + RIR diagnostics.

Settings (documented, enforced in configure()):
  * c = 343 m/s via pra.constants (room.c asserted); temperature/humidity not passed.
  * ray_tracing=False, use_rand_ism=False, air_absorption=False -> deterministic ISM.
  * rir_hpf_enable = False: pra's optional 10 Hz high-pass is disabled so the room direct path is
    directly comparable with the analytical simulator (it would be identical on all channels anyway).
  * Uniform frequency-independent energy absorption e on all walls (pra.Material(e)); amplitude
    reflection coefficient sqrt(1 - e).
  * pra places every image with an 81-tap windowed-sinc fractional delay centred at
    global_delay = frac_delay_length // 2 = 40 samples; RIR sample n <-> physical time (n - 40)/fs.
    The observation crop is shifted by +global_delay so its time base equals the analytical one
    (verified in tests/test_room.py).
  * pra direct-path amplitude is 1/r (simulation/ism.py: att / dist), i.e. the analytical model
    divided by 1/(4 pi); a constant scale with no effect on TDOA or SNR-normalised observations.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import psutil
import pyroomacoustics as pra
from scipy import signal as sps

from .freefield import Layout, taper
from .geometry import C_NOMINAL


def configure(c: float = C_NOMINAL) -> int:
    pra.constants.set("c", float(c))
    pra.constants.set("rir_hpf_enable", False)
    return global_delay()


def global_delay() -> int:
    return int(pra.constants.get("frac_delay_length")) // 2


@dataclass(frozen=True)
class RoomSpec:
    dims: tuple
    e_absorption: float
    max_order: int


def _rss_mib() -> float:
    return psutil.Process().memory_info().rss / 2**20


def compute_rirs(spec: RoomSpec, mic_xyz: np.ndarray, src_xyz: np.ndarray, fs: int = 16000,
                 sequential_sources: bool = True) -> dict:
    """RIRs[s][m] for each source s and mic m.  Sequential mode builds one room per source to bound memory."""
    from .resources import check_before_rir
    gd = configure()
    src_xyz = np.atleast_2d(np.asarray(src_xyz, float))
    groups = [[s] for s in range(len(src_xyz))] if sequential_sources else [list(range(len(src_xyz)))]
    rirs: list = [None] * len(src_xyz)
    t_total, rss_max = 0.0, _rss_mib()
    for grp in groups:
        room = pra.ShoeBox(list(spec.dims), fs=fs, materials=pra.Material(float(spec.e_absorption)),
                           max_order=int(spec.max_order), ray_tracing=False, use_rand_ism=False,
                           air_absorption=False)
        if abs(room.c - C_NOMINAL) > 1e-12:
            raise RuntimeError(f"simulator sound speed {room.c} != {C_NOMINAL}")
        for s in grp:
            room.add_source(src_xyz[s].tolist())
        room.add_microphone_array(np.asarray(mic_xyz, float).T)
        check_before_rir(spec.max_order)          # resource policy, before each RIR computation
        t0 = time.perf_counter()
        room.compute_rir()
        t_total += time.perf_counter() - t0
        rss_max = max(rss_max, _rss_mib())
        for k, s in enumerate(grp):
            rirs[s] = [np.asarray(room.rir[m][k], float).copy() for m in range(len(mic_xyz))]
        del room
    return {"rirs": rirs, "global_delay": gd, "c": C_NOMINAL, "compute_s": t_total, "rss_max_mib_sampled": rss_max}


def room_observation(source: np.ndarray, rirs_one_source: list, layout: Layout, gd: int) -> np.ndarray:
    """Convolve the (tapered) source with each mic RIR and crop the steady-state observation."""
    longest = max(h.size for h in rirs_one_source)
    if longest > layout.n_start:
        raise ValueError(f"RIR length {longest} exceeds pre-roll {layout.n_start}: crop would not be steady state")
    s = taper(source, layout.taper)
    a, b = layout.n_start + gd, layout.n_start + gd + layout.n_obs
    return np.stack([sps.oaconvolve(s, h)[a:b] for h in rirs_one_source])


# ----------------------------------------------------------------------------- image-source geometry
def _axis_orders(L: float, xs: float, xm: float, max_n: int) -> dict:
    """Min squared offset per reflection count along one axis: image x = 2mL + (1-2p) xs, count |2m-p|."""
    best: dict = {}
    for m in range(-(max_n // 2) - 2, max_n // 2 + 3):
        for p in (0, 1):
            n = abs(2 * m - p)
            if n > max_n:
                continue
            d2 = (2 * m * L + (1 - 2 * p) * xs - xm) ** 2
            if d2 < best.get(n, math.inf):
                best[n] = d2
    return best


def min_image_distance(dims, src, mic, order: int) -> float:
    """Shortest path length among image sources of EXACTLY the given reflection order."""
    ax = [_axis_orders(dims[i], src[i], mic[i], order) for i in range(3)]
    best = math.inf
    for nx, dx in ax[0].items():
        for ny, dy in ax[1].items():
            nz = order - nx - ny
            if nz in ax[2]:
                best = min(best, dx + dy + ax[2][nz])
    return math.sqrt(best)


def first_missing_arrival_s(dims, src, mic, max_order: int, c: float = C_NOMINAL) -> float:
    """Arrival time of the earliest reflection NOT simulated (order max_order + 1): after this
    time the truncated ISM response is incomplete."""
    return min_image_distance(dims, src, mic, max_order + 1) / c


# ----------------------------------------------------------------------------- RT60 (Schroeder T30)
def schroeder_t30(h: np.ndarray, fs: int, gd: int, t_direct_s: float, decimate_to: int = 200) -> dict:
    """T30 from the Schroeder backward-integrated energy decay curve, starting at the direct path.

    Fit range -5..-35 dB (least squares), RT60 = -60 / slope.  Times are physical (emission = 0).
    Invalid if the EDC never reaches -35 dB within the RIR.
    """
    # direct path sits at index gd + t*fs; its windowed-sinc support starts gd samples earlier
    i0 = max(0, int(round(t_direct_s * fs)))
    e = h[i0:] ** 2
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10 * np.log10(np.maximum(edc / edc[0], 1e-300))
    t_phys = (np.arange(i0, h.size) - gd) / fs
    out = {"valid": False, "rt60_s": float("nan"), "t_minus5_s": float("nan"), "t_minus35_s": float("nan"),
           "r2": float("nan"), "edc_min_db": float(edc_db[-2]) if edc_db.size > 1 else float("nan")}
    i5 = np.nonzero(edc_db <= -5.0)[0]
    i35 = np.nonzero(edc_db <= -35.0)[0]
    if i5.size == 0 or i35.size == 0 or i35[0] <= i5[0] + 2:
        return out
    sl = slice(i5[0], i35[0] + 1)
    A = np.column_stack([t_phys[sl], np.ones(sl.stop - sl.start)])
    coef, *_ = np.linalg.lstsq(A, edc_db[sl], rcond=None)
    fit = A @ coef
    ss_res = float(np.sum((edc_db[sl] - fit) ** 2))
    ss_tot = float(np.sum((edc_db[sl] - edc_db[sl].mean()) ** 2))
    step = max(1, edc_db.size // decimate_to)
    out.update(valid=bool(coef[0] < 0), rt60_s=float(-60.0 / coef[0]) if coef[0] < 0 else float("nan"),
               t_minus5_s=float(t_phys[i5[0]]), t_minus35_s=float(t_phys[i35[0]]),
               r2=1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
               edc_t_s=t_phys[::step].round(5).tolist(), edc_db=edc_db[::step].round(3).tolist())
    return out


def rir_diagnostics(spec: RoomSpec, mic_xyz, src_xyz, rirs: list, gd: int, fs: int = 16000,
                    c: float = C_NOMINAL, keep_edc: bool = False) -> list[dict]:
    """Per (source, mic): T30, truncation check (t_-35 must precede the first missing reflection)."""
    rows = []
    for s, srcp in enumerate(np.atleast_2d(src_xyz)):
        for m, micp in enumerate(np.asarray(mic_xyz)):
            t_dir = float(np.linalg.norm(srcp - micp)) / c
            d = schroeder_t30(rirs[s][m], fs, gd, t_dir)
            t_miss = first_missing_arrival_s(spec.dims, srcp, micp, spec.max_order, c)
            d.update(source=s, mic=m, t_direct_s=t_dir, t_first_missing_s=t_miss, rir_len=int(rirs[s][m].size),
                     truncated=bool((not d["valid"]) or d["t_minus35_s"] > t_miss))
            if not keep_edc:
                d.pop("edc_t_s", None); d.pop("edc_db", None)
            rows.append(d)
    return rows


def summarize_rt60(rows: list[dict], target_s: float, tol: float = 0.20) -> dict:
    """Room-level summary: median T30 over all valid (source, mic) channels.

    PASS iff every channel is valid and untruncated AND |median/target - 1| <= tol.
    (Truncated channels are never accepted on the basis of an extrapolated estimate.)
    """
    vals = np.array([r["rt60_s"] for r in rows if r["valid"]])
    n_trunc = int(sum(r["truncated"] for r in rows))
    med = float(np.median(vals)) if vals.size else float("nan")
    return {"target_s": target_s, "n_channels": len(rows), "n_valid": int(vals.size), "n_truncated": n_trunc,
            "median_s": med, "min_s": float(vals.min()) if vals.size else float("nan"),
            "max_s": float(vals.max()) if vals.size else float("nan"),
            "iqr_s": float(np.subtract(*np.percentile(vals, [75, 25]))) if vals.size else float("nan"),
            "rel_err_median": med / target_s - 1 if vals.size else float("nan"),
            "pass": bool(vals.size == len(rows) and n_trunc == 0 and abs(med / target_s - 1) <= tol)}


class OrderGateError(RuntimeError):
    """Raised when an untruncated RIR would need an image-source order above the permitted cap."""


class CalibrationError(RuntimeError):
    """Raised when a room condition fails the approved acceptance policy (stop; never resample)."""


CAL_ACCEPT_TOL = 0.05     # within 5 %: accept
CAL_OUTER_TOL = 0.20      # 5-20 %: accept with explicit warning; beyond 20 %: stop


def calibration_acceptance(summary: dict, target_s: float) -> dict:
    """Approved policy: every channel valid and untruncated (else stop); |median/target - 1| <= 5 %
    accept; <= 20 % accept with warning; otherwise stop.  Raises CalibrationError on stop."""
    if summary["n_valid"] != summary["n_channels"] or summary["n_truncated"] != 0:
        raise CalibrationError(f"invalid/truncated channels: {summary['n_channels'] - summary['n_valid']} invalid, "
                               f"{summary['n_truncated']} truncated (target {target_s} s)")
    rel = summary["median_s"] / target_s - 1
    if not math.isfinite(rel) or abs(rel) > CAL_OUTER_TOL:
        raise CalibrationError(f"median T30 {summary['median_s']:.4f} s is {rel:+.1%} from target {target_s} s "
                               f"(outer limit {CAL_OUTER_TOL:.0%})")
    if abs(rel) <= CAL_ACCEPT_TOL:
        return {"status": "accepted", "rel_err": rel, "warning": None}
    return {"status": "accepted_with_warning", "rel_err": rel,
            "warning": f"CALIBRATION WARNING: median T30 {rel:+.1%} from target {target_s} s (within 20 %, outside 5 %)"}


def _untruncated(dims, e_abs, order, rt60_target, mic_xyz, src_xyz, max_order_cap, escalate, max_steps, history):
    for _ in range(max_steps + 1):
        if order > max_order_cap:
            raise OrderGateError(f"order {order} > cap {max_order_cap} (rt60={rt60_target}, dims={dims})")
        spec = RoomSpec(tuple(float(d) for d in dims), float(e_abs), int(order))
        out = compute_rirs(spec, mic_xyz, src_xyz)
        rows = rir_diagnostics(spec, mic_xyz, src_xyz, out["rirs"], out["global_delay"])
        summ = summarize_rt60(rows, rt60_target)
        history.append({"e_absorption": float(e_abs), "order": int(order), "n_truncated": summ["n_truncated"],
                        "median_t30_s": summ["median_s"], "compute_s": out["compute_s"]})
        if summ["n_truncated"] == 0:
            return spec, out, rows, summ, order
        order = int(math.ceil(order * escalate))
    raise RuntimeError(f"RIR still truncated after {max_steps} escalations: {history}")


def simulate_room_condition(dims, rt60_target: float, mic_xyz, src_xyz, max_order_cap: int,
                            escalate: float = 1.25, max_steps: int = 4, calibrate: bool = False,
                            cal_tol: float = 0.05, cal_max_iter: int = 6, start_order: int | None = None,
                            authorization: str | None = None) -> dict:
    """Room condition with a documented order rule and (optional) absorption calibration.

    Order rule: start at start_order (the lowest order validated by the room-order pilot for this
    RT60 level; default pra.inverse_sabine's order); if ANY (source, mic) channel is truncated
    (EDC reaches -35 dB after the first missing reflection) multiply the order by 1.25 and
    recompute; never exceed max_order_cap (raises OrderGateError instead of truncating).

    Calibration (OFF by default; original design uses Sabine absorption.  Milestone 1 finding: untruncated ISM T30 exceeds the Sabine target by ~+8% at
    0.25 s and ~+38% at 0.5 s in a 6x5x3 m room): starting from the Sabine absorption e, update the
    Eyring exponent a = -ln(1-e) <- a * T30_median / target until |T30_median/target - 1| <= cal_tol,
    using ALL (source, mic) channels of the room and only untruncated RIRs.  Acceptance remains the
    +-20% / no-truncation rule of summarize_rt60.
    """
    from .resources import check_order_cap
    check_order_cap(max_order_cap, authorization)   # policy: escalation only through order 72
    e_abs, order = pra.inverse_sabine(rt60_target, list(dims))
    if start_order is not None:
        order = int(start_order)
    history: list = []
    for it in range(cal_max_iter if calibrate else 1):
        spec, out, rows, summ, order = _untruncated(dims, e_abs, order, rt60_target, mic_xyz, src_xyz,
                                                    max_order_cap, escalate, max_steps, history)
        ratio = summ["median_s"] / rt60_target
        if not calibrate or abs(ratio - 1) <= cal_tol:
            break
        a = -math.log(1.0 - e_abs) * ratio
        e_abs = min(max(1.0 - math.exp(-a), 0.01), 0.99)
    acceptance = calibration_acceptance(summ, rt60_target)   # raises CalibrationError -> stop
    return {"spec": spec, "rirs": out["rirs"], "global_delay": out["global_delay"], "channels": rows,
            "summary": summ, "order_history": history, "calibrated": bool(calibrate),
            "calibration_converged": bool(abs(summ["median_s"] / rt60_target - 1) <= cal_tol),
            "acceptance": acceptance}


# ----------------------------------------------------------------------------- acoustic descriptors (reporting only)
INBAND_FILTER = {"type": "butterworth_bandpass_sosfiltfilt", "design_order": 4, "band_hz": (300.0, 1400.0),
                 "zero_pad_s": 0.2, "drr_direct_halfwidth_s": 0.0025}


def inband_descriptors(rirs: list, mic_xyz, src_xyz, gd: int, fs: int = 16000, c: float = C_NOMINAL) -> dict:
    """Realized in-band (300-1400 Hz) T30-derived RT60 and in-band DRR per (source, mic), from EXISTING RIRs.

    Same definitions as the M2A audit (docs/ACOUSTICS_AUDIT_M2A.md): zero-phase Butterworth band-pass
    (design order 4, sosfiltfilt) after 0.2 s zero padding; Schroeder T30 (-5..-35 dB) from the direct
    path; DRR = energy within +-2.5 ms of the direct path vs the rest of the filtered RIR.
    Reporting only: never used by localization, calibration, configuration or success criteria.
    Undefined values are NaN with valid=False and a reason."""
    sos = sps.butter(INBAND_FILTER["design_order"], INBAND_FILTER["band_hz"], btype="bandpass", fs=fs, output="sos")
    w = int(round(INBAND_FILTER["drr_direct_halfwidth_s"] * fs))
    rows = []
    for s, srcp in enumerate(np.atleast_2d(src_xyz)):
        for m, micp in enumerate(np.asarray(mic_xyz)):
            h = np.asarray(rirs[s][m], float)
            t_dir = float(np.linalg.norm(np.asarray(srcp) - np.asarray(micp))) / c
            row = {"source": s, "mic": m, "inband_t30_s": float("nan"), "inband_r2": float("nan"),
                   "inband_drr_db": float("nan"), "valid": False, "reason": None}
            if h.size == 0 or not np.all(np.isfinite(h)) or not np.any(h):
                row["reason"] = "empty or non-finite RIR"; rows.append(row); continue
            hb = sps.sosfiltfilt(sos, np.concatenate([h, np.zeros(int(INBAND_FILTER["zero_pad_s"] * fs))]))
            d = schroeder_t30(hb, fs, gd, t_dir)
            i_dir = gd + int(round(t_dir * fs))
            e_dir = float(np.sum(hb[max(0, i_dir - w):i_dir + w] ** 2)); e_rest = float(np.sum(hb ** 2)) - e_dir
            if e_dir > 0 and e_rest > 0:
                row["inband_drr_db"] = 10 * math.log10(e_dir / e_rest)
            if d["valid"]:
                row.update(inband_t30_s=d["rt60_s"], inband_r2=d["r2"])
            row["valid"] = bool(d["valid"] and math.isfinite(row["inband_drr_db"]))
            if not row["valid"]:
                row["reason"] = "EDC did not reach -35 dB / non-negative slope" if not d["valid"] else "DRR undefined"
            rows.append(row)
    t30 = [r["inband_t30_s"] for r in rows if r["valid"]]
    drr = [r["inband_drr_db"] for r in rows if r["valid"]]
    return {"definition": {k: list(v) if isinstance(v, tuple) else v for k, v in INBAND_FILTER.items()},
            "n_channels": len(rows), "n_valid": len(t30),
            "inband_t30_median_s": float(np.median(t30)) if t30 else None,
            "inband_drr_median_db": float(np.median(drr)) if drr else None,
            "undefined_reason": None if t30 else "no valid channel", "channels": rows}
