"""Run a (development-only) experiment: simulate observations, apply all methods, save raw results.

Outputs (in outdir): manifest.json (config, groups, room/RT60 diagnostics, run metadata),
observations.csv (one row per observation x method), sim_timing.json.
Estimator latency is NOT measured here (see ssl_doa.bench) to keep instrumentation separate.
"""
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from . import geometry as G
from .estimators import Localizer
from .freefield import Layout, simulate_freefield
from .room import inband_descriptors, simulate_room_condition
from .scenarios import make_group, validate_group
from .signals import BandEnergy, make_rng, make_source, mix_at_inband_snr

ACOUSTIC_RT60 = {"free": None, "rt025": 0.25, "rt050": 0.50}
METHOD_ORDER = ("cc", "gcc", "srp", "oracle")
PENALTY_DEG = 180.0


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _row(base: dict, est, tdoa_exact_s: np.ndarray, fs: int) -> dict:
    err = float(G.circular_error_deg(est.azimuth_deg, base["azimuth_true_deg"])) if est.valid else float("nan")
    row = dict(base, method=est.method, valid=int(est.valid),
               azimuth_est_deg=est.azimuth_deg, error_deg=err,
               error_penalized_deg=err if est.valid else PENALTY_DEG, flags=";".join(est.flags),
               u_norm=est.diag.get("u_norm", float("nan")))
    if est.tdoa_s is not None and est.method in ("cc", "gcc"):
        te = np.asarray(est.tdoa_s) * fs
        row["tdoa_est_samples"] = ";".join(f"{v:.5f}" for v in te)
        row["tdoa_abs_err_mean_samples"] = float(np.nanmean(np.abs(te - tdoa_exact_s * fs)))
        row["n_pairs_at_boundary"] = int(sum(p.get("at_boundary", False) for p in est.diag.get("pairs", [])))
    else:
        row["tdoa_est_samples"] = ""
        row["tdoa_abs_err_mean_samples"] = float("nan")
        row["n_pairs_at_boundary"] = 0
    row["tdoa_exact_samples"] = ";".join(f"{v:.5f}" for v in tdoa_exact_s * fs)
    return row


def iter_observations(cfg: dict, groups_meta: list, timing: dict, be: BandEnergy, lay: Layout, log=print):
    """Yield (base_metadata, observation (4, n_obs), exact direct-path TDOA) for every scenario cell.

    Shared by the accuracy run and the latency benchmark so both see identical observations."""
    from .room import room_observation
    split, root = cfg["split"], int(cfg["root_seed"])
    for gidx in cfg["groups"]:
        gr = make_group(root, split, gidx, cfg)
        bad = validate_group(gr, cfg)
        if bad:
            raise RuntimeError(f"group {gidx} failed geometry validation: {bad}")
        mics, srcs = np.array(gr["mic_xyz"]), np.array(gr["source_xyz"])
        gr["conditions"] = {}
        groups_meta.append(gr)
        sources = [make_source(gr["source_kind"][k], lay.n_total, lay.fs, make_rng(root, split, "source", gidx, k))
                   for k in range(len(srcs))]
        for a_idx, acoustic in enumerate(cfg["acoustic"]):
            rt = ACOUSTIC_RT60[acoustic]
            if rt is not None:
                t0 = time.perf_counter()
                rc = simulate_room_condition(gr["dims"], rt, mics, srcs, int(cfg["max_order_cap"]),
                                             calibrate=bool(cfg.get("rt60_calibration", False)),
                                             start_order=cfg.get("room_order", {}).get(acoustic))
                timing["room_rir_s"].append(time.perf_counter() - t0)
                gr["conditions"][acoustic] = {"e_absorption": rc["spec"].e_absorption, "max_order": rc["spec"].max_order,
                                              "order_history": rc["order_history"], "rt60_summary": rc["summary"],
                                              "calibration_converged": rc["calibration_converged"],
                                              "calibration_acceptance": rc["acceptance"],
                                              "nominal_rt60_s": rt,
                                              "realized_broadband_t30_median_s": rc["summary"]["median_s"],
                                              "inband_descriptors": inband_descriptors(rc["rirs"], mics, srcs,
                                                                                       rc["global_delay"]),
                                              "channels": rc["channels"]}
                if rc["acceptance"]["warning"]:
                    log(f"  group {gidx} {acoustic}: {rc['acceptance']['warning']}")
                log(f"  group {gidx} {acoustic}: e={rc['spec'].e_absorption:.3f} order {rc['spec'].max_order} "
                    f"iters {len(rc['order_history'])} T30 median "
                    f"{rc['summary']['median_s']:.3f}s ({rc['summary']['rel_err_median']:+.1%}) pass={rc['summary']['pass']} acceptance={rc['acceptance']['status']}")
            for k in range(len(srcs)):
                t0 = time.perf_counter()
                if rt is None:
                    clean, _ = simulate_freefield(sources[k], srcs[k], mics, lay)
                    timing["freefield_s"].append(time.perf_counter() - t0)
                else:
                    clean = room_observation(sources[k], rc["rirs"][k], lay, rc["global_delay"])
                    timing["room_conv_s"].append(time.perf_counter() - t0)
                tdoa_exact = G.exact_tdoa(srcs[k], mics)
                noise_unit = make_rng(root, split, "noise", gidx, k, a_idx).standard_normal(clean.shape)
                conds = ([("clean", None)] if cfg.get("include_noiseless", True) else []) + \
                        [(f"{s:g}", float(s)) for s in cfg["snr_db"]]
                for label, snr in conds:
                    if snr is None:
                        x, info = clean, {"snr_target_inband_db": float("inf"), "snr_realized_inband_db": float("inf"),
                                          "snr_realized_fullband_db": float("inf")}
                    else:
                        x, info = mix_at_inband_snr(clean, noise_unit, snr, be)
                    base = {"obs_id": f"{split}-g{gidx:02d}-d{k}-{acoustic}-{label}", "split": split, "group": gidx,
                            "direction": k, "azimuth_true_deg": gr["azimuth_array_deg"][k],
                            "distance_m": gr["distance_m"][k], "source_kind": gr["source_kind"][k],
                            "acoustic": acoustic, "rt60_target_s": rt if rt is not None else 0.0, "snr": label,
                            "snr_target_inband_db": info["snr_target_inband_db"],
                            "snr_realized_inband_db": info["snr_realized_inband_db"],
                            "snr_realized_fullband_db": info["snr_realized_fullband_db"],
                            "snr_inband_per_mic_db": ";".join(f"{v:.3f}" for v in info.get("snr_inband_per_mic_db", [])),
                            "signal_power_inband_mean": float(np.mean(info["signal_power_inband"])) if "signal_power_inband" in info else float("nan"),
                            "noise_power_inband_mean": float(np.mean(info["noise_power_inband"])) if "noise_power_inband" in info else float("nan")}
                    yield base, x, tdoa_exact
            if rt is not None:
                del rc


def new_timing() -> dict:
    return {"room_rir_s": [], "room_conv_s": [], "freefield_s": [], "estimate_all_methods_s": []}


def run_experiment(cfg: dict, outdir: str | Path, log=print) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    lay = Layout(**cfg.get("layout", {}))
    loc = Localizer(fs=lay.fs, n_obs=lay.n_obs, band=tuple(cfg.get("band_hz", (300.0, 1400.0))))
    be = BandEnergy(lay.fs, loc.fe.nfft, loc.fe.band)
    rows, groups_meta, timing = [], [], new_timing()
    proc = psutil.Process()
    t_run = time.perf_counter()
    last_group = None
    for base, x, tdoa_exact in iter_observations(cfg, groups_meta, timing, be, lay, log):
        if base["group"] != last_group and last_group is not None:
            log(f"group {last_group} done: {len(rows)} rows, rss {proc.memory_info().rss / 2**20:.0f} MiB")
        last_group = base["group"]
        t0 = time.perf_counter()
        ests = [loc.estimate(m, x) for m in ("cc", "gcc", "srp")] + [loc.oracle(tdoa_exact)]
        timing["estimate_all_methods_s"].append(time.perf_counter() - t0)
        rows.extend(_row(base, e, tdoa_exact, lay.fs) for e in ests)
    log(f"group {last_group} done: {len(rows)} rows, rss {proc.memory_info().rss / 2**20:.0f} MiB")
    mi = proc.memory_info()
    meta = {"config": cfg, "git_commit": _git_commit(), "python": sys.version, "platform": platform.platform(),
            "run_wall_s": time.perf_counter() - t_run,
            "peak_wset_mib": getattr(mi, "peak_wset", float("nan")) / 2**20, "rss_end_mib": mi.rss / 2**20,
            "available_gib_end": psutil.virtual_memory().available / 2**30,
            "n_observations": len(rows) // len(METHOD_ORDER), "n_rows": len(rows),
            "srp_table_mib": loc.srp.table_bytes / 2**20, "srp_init_s": loc.srp.init_s, "groups": groups_meta}
    with open(outdir / "observations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (outdir / "manifest.json").write_text(json.dumps(meta, indent=1, default=float))
    tsum = {k: {"n": len(v), "median_ms": float(np.median(v) * 1e3) if v else None,
                "p95_ms": float(np.percentile(v, 95) * 1e3) if v else None, "total_s": float(np.sum(v))}
            for k, v in timing.items()}
    (outdir / "sim_timing.json").write_text(json.dumps(tsum, indent=1))
    return meta
