"""Metrics, condition tables, room-group paired contrasts and a percentile cluster bootstrap.

Primary endpoint (provisional, pre-freeze): for each room group, the mean over the 8 noisy
reverberant cells (2 RT60 x 4 SNR) of the cell mean penalised circular error (6 directions),
i.e. equal weight per condition and per group.  Primary contrast: C (srp) vs A (cc).
Relative reduction = 1 - MAE_candidate / MAE_baseline (positive = improvement; undefined if the
baseline is 0).  Bootstrap resamples room groups (paired), percentile interval, fixed seed.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

NOISY_REVERB = ("rt025", "rt050")
NOISY_SNRS = ("20", "10", "0", "-5")


def load_rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("error_deg", "error_penalized_deg", "azimuth_true_deg", "tdoa_abs_err_mean_samples",
                  "snr_realized_inband_db", "snr_target_inband_db", "snr_realized_fullband_db"):
            r[k] = float(r[k])
        r["valid"] = int(r["valid"]); r["group"] = int(r["group"])
    return rows


def metrics(errs_pen: np.ndarray, valid: np.ndarray, tdoa_err=None) -> dict:
    e = np.asarray(errs_pen, float)
    out = {"n": int(e.size), "mae_deg": float(e.mean()), "median_deg": float(np.median(e)),
           "p90_deg": float(np.percentile(e, 90)), "p95_deg": float(np.percentile(e, 95)),
           "pct_within_5": float(np.mean(e <= 5) * 100), "pct_within_10": float(np.mean(e <= 10) * 100),
           "pct_over_30": float(np.mean(e > 30) * 100), "invalid_rate_pct": float(np.mean(1 - np.asarray(valid)) * 100)}
    if tdoa_err is not None and np.any(np.isfinite(tdoa_err)):
        out["tdoa_abs_err_mean_samples"] = float(np.nanmean(tdoa_err))
    return out


def condition_table(rows) -> dict:
    cell = defaultdict(list)
    for r in rows:
        cell[(r["method"], r["acoustic"], r["snr"])].append(r)
    out = {}
    for (m, a, s), rs in sorted(cell.items()):
        out[f"{m}|{a}|{s}"] = metrics([r["error_penalized_deg"] for r in rs], [r["valid"] for r in rs],
                                      [r["tdoa_abs_err_mean_samples"] for r in rs])
    return out


def group_endpoint(rows, methods=("cc", "gcc", "srp", "oracle"), acoustic=NOISY_REVERB, snrs=NOISY_SNRS) -> dict:
    """{method: {group: endpoint}} with equal weighting of the acoustic x SNR cells."""
    cell = defaultdict(list)
    for r in rows:
        if r["acoustic"] in acoustic and r["snr"] in snrs:
            cell[(r["method"], r["group"], r["acoustic"], r["snr"])].append(r["error_penalized_deg"])
    out = defaultdict(dict)
    groups = sorted({k[1] for k in cell})
    for m in methods:
        for gi in groups:
            vals = [np.mean(cell[(m, gi, a, s)]) for a in acoustic for s in snrs if (m, gi, a, s) in cell]
            if len(vals) != len(acoustic) * len(snrs):
                raise ValueError(f"missing cells for method {m} group {gi}")
            out[m][gi] = float(np.mean(vals))
    return dict(out)


ZERO_BASELINE_DEG = 1e-9   # protocol: a baseline MAE below this is effectively zero -> R undefined


def relative_reduction(mae_candidate: float, mae_baseline: float) -> float:
    if not (abs(mae_baseline) >= ZERO_BASELINE_DEG):
        return float("nan")  # undefined (also for NaN input)
    return 1.0 - mae_candidate / mae_baseline


def paired_contrast(ep: dict, candidate: str, baseline: str, n_boot: int = 10000, seed: int = 20261210) -> dict:
    groups = sorted(ep[baseline])
    b = np.array([ep[baseline][g] for g in groups])
    c = np.array([ep[candidate][g] for g in groups])
    d = b - c  # positive = candidate better
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    bd = d[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    n_undef = int(np.sum(~(np.abs(bb) >= ZERO_BASELINE_DEG)))
    if n_undef == 0:
        rr = 1.0 - c[idx].mean(axis=1) / bb
        rel_ci = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
    else:   # never report infinities: the relative CI is undefined if any resample has a ~zero baseline
        rel_ci = None
    return {"candidate": candidate, "baseline": baseline, "n_groups": len(groups),
            "groups": groups, "baseline_by_group": b.tolist(), "candidate_by_group": c.tolist(),
            "diff_by_group": d.tolist(), "mae_baseline": float(b.mean()), "mae_candidate": float(c.mean()),
            "mean_diff_deg": float(d.mean()), "sd_diff_deg": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
            "rel_reduction": relative_reduction(float(c.mean()), float(b.mean())),
            "boot_ci95_diff_deg": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
            "boot_ci95_rel_reduction": rel_ci, "boot_n_undefined_rel_resamples": n_undef,
            "boot_rel_ci_note": None if rel_ci is not None else
            f"relative CI undefined: {n_undef} of {n_boot} resamples have baseline MAE < {ZERO_BASELINE_DEG} deg",
            "n_boot": n_boot, "boot_seed": seed,
            "ci_halfwidth_t_approx_deg": float(2.0 * d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")}


def summarize(indir) -> dict:
    indir = Path(indir)
    rows = load_rows(indir / "observations.csv")
    out = {"condition_table": condition_table(rows)}
    noisy = [r for r in rows if r["snr"] != "clean"]
    snr_dev = [abs(r["snr_realized_inband_db"] - r["snr_target_inband_db"]) for r in noisy if r["method"] == "cc"]
    out["snr_check"] = {"n": len(snr_dev), "max_abs_dev_db": float(max(snr_dev)) if snr_dev else None,
                        "fullband_minus_inband_db_mean": float(np.mean([r["snr_realized_fullband_db"] - r["snr_realized_inband_db"]
                                                                        for r in noisy if r["method"] == "cc"])) if noisy else None}
    out["invalid"] = [{k: r[k] for k in ("obs_id", "method", "flags")} for r in rows if not r["valid"]]
    out["by_method_overall_noisy_reverb"] = {}
    for m in ("cc", "gcc", "srp", "oracle"):
        rs = [r for r in rows if r["method"] == m and r["acoustic"] in NOISY_REVERB and r["snr"] in NOISY_SNRS]
        if rs:
            out["by_method_overall_noisy_reverb"][m] = metrics([r["error_penalized_deg"] for r in rs], [r["valid"] for r in rs],
                                                               [r["tdoa_abs_err_mean_samples"] for r in rs])
    try:
        ep = group_endpoint(rows)
        out["group_endpoint"] = {m: {str(k): v for k, v in d.items()} for m, d in ep.items()}
        out["contrasts"] = [paired_contrast(ep, "srp", "cc"), paired_contrast(ep, "gcc", "cc"),
                            paired_contrast(ep, "srp", "gcc")]
    except (ValueError, KeyError) as e:
        out["group_endpoint_error"] = str(e)
    clean = [r for r in rows if r["snr"] == "clean" and r["acoustic"] == "free"]
    out["clean_freefield_mae"] = {m: float(np.mean([r["error_penalized_deg"] for r in clean if r["method"] == m]))
                                  for m in ("cc", "gcc", "srp", "oracle") if clean}
    (indir / "summary.json").write_text(json.dumps(out, indent=1))
    return out
