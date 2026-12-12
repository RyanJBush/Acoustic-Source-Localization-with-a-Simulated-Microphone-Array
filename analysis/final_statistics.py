"""Final held-out statistics, recomputed from the full-precision predictions.

Reads results/heldout/{observations.csv,manifest.json,summary.json} and results/bench/bench_m2a.json, and
writes results/final/final_statistics.json and results/final/final_statistics_check.txt.

This is post-hoc reporting code, kept outside the frozen directories (src/, configs/, scripts/, tests/).
It does not import ssl_doa.stats. It recomputes the circular errors, the per-group endpoint (the mean of
the 8 noisy reverberant cells), the paired contrasts, the 10,000-resample PCG64 room-group bootstrap
(seed 20261210) and the four pre-registered success criteria. It then compares each value with the
frozen pipeline's summary.json.

Usage:  python analysis/final_statistics.py [--split heldout]
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="heldout")
a = ap.parse_args()
IN = ROOT / "results" / a.split
OUT = ROOT / "results" / "final"
METHODS = ("cc", "gcc", "srp", "oracle")
REVERB, SNRS = ("rt025", "rt050"), ("20", "10", "0", "-5")
SEED, NBOOT, ZERO = 20261210, 10000, 1e-9
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


rows = list(csv.DictReader(open(IN / "observations.csv", newline="", encoding="utf-8")))
man = json.loads((IN / "manifest.json").read_text())
summ = json.loads((IN / "summary.json").read_text())

# ---------------------------------------------------------------- counts and identities
noisy = [r for r in rows if r["snr"] != "clean"]
cfg = man["config"]
n_groups, n_dir = len(cfg["groups"]), cfg["n_directions"]
exp_noisy = n_groups * n_dir * len(cfg["acoustic"]) * len(cfg["snr_db"])
exp_clean = n_groups * n_dir * len(cfg["acoustic"])
check("observations", len({r["obs_id"] for r in rows}) == exp_noisy + exp_clean, f"{len({r['obs_id'] for r in rows})}")
check("noisy / noiseless observations", len({r["obs_id"] for r in noisy}) == exp_noisy and
      len({r["obs_id"] for r in rows if r["snr"] == "clean"}) == exp_clean, f"{exp_noisy} / {exp_clean}")
check("prediction rows", len(rows) == (exp_noisy + exp_clean) * len(METHODS), f"{len(rows)}")
check("unique (obs_id, method)", len({(r["obs_id"], r["method"]) for r in rows}) == len(rows))
ids = {m: {r["obs_id"] for r in rows if r["method"] == m} for m in METHODS}
check("identical observation identities across methods", all(ids[m] == ids["cc"] for m in METHODS))
check("split label", {r["split"] for r in rows} == {a.split})

# ---------------------------------------------------------------- true azimuth and circular errors
truth = {}
for g in man["groups"]:
    for d, az in enumerate(g["azimuth_array_deg"]):
        truth[(int(g["group"]), d)] = az
check("true azimuth equals manifest geometry", all(abs(float(r["azimuth_true_deg"]) - truth[(int(r["group"]), int(r["direction"]))]) < 1e-9 for r in rows))
max_err_dev, pen_ok = 0.0, True
for r in rows:
    valid = int(r["valid"])
    if valid:
        d = (float(r["azimuth_est_deg"]) - float(r["azimuth_true_deg"]) + 180.0) % 360.0 - 180.0
        e = abs(d)
        max_err_dev = max(max_err_dev, abs(e - float(r["error_deg"])))
        pen_ok &= abs(float(r["error_penalized_deg"]) - e) < 1e-9
    else:
        pen_ok &= float(r["error_penalized_deg"]) == 180.0
    r["_e"] = float(r["error_penalized_deg"])
check("circular error recomputed from estimate and truth", max_err_dev < 1e-9, f"max dev {max_err_dev:.2e} deg")
check("penalised error (180 deg if invalid, else circular error)", pen_ok)


def metrics(rs):
    e = np.array([r["_e"] for r in rs])
    v = np.array([int(r["valid"]) for r in rs])
    out = {"n": int(e.size), "mae_deg": float(e.mean()), "median_deg": float(np.median(e)),
           "p90_deg": float(np.percentile(e, 90)), "p95_deg": float(np.percentile(e, 95)),
           "pct_within_5": float(np.mean(e <= 5) * 100), "pct_within_10": float(np.mean(e <= 10) * 100),
           "pct_over_30": float(np.mean(e > 30) * 100), "invalid_rate_pct": float(np.mean(1 - v) * 100)}
    t = np.array([float(r["tdoa_abs_err_mean_samples"]) for r in rs])
    if np.any(np.isfinite(t)):
        out["tdoa_abs_err_mean_samples"] = float(np.nanmean(t))
    return out


primary = {m: [r for r in rows if r["method"] == m and r["acoustic"] in REVERB and r["snr"] in SNRS] for m in METHODS}
check("primary observations per method", all(len(primary[m]) == n_groups * n_dir * 8 for m in METHODS), f"{len(primary['cc'])}")
overall = {m: metrics(primary[m]) for m in METHODS}
cond = {}
for m in METHODS:
    for ac in cfg["acoustic"]:
        for s in list(SNRS) + ["clean"]:
            rs = [r for r in rows if r["method"] == m and r["acoustic"] == ac and r["snr"] == s]
            cond[f"{m}|{ac}|{s}"] = metrics(rs)
by_snr = {m: {s: metrics([r for r in primary[m] if r["snr"] == s]) for s in SNRS} for m in METHODS}

# ---------------------------------------------------------------- endpoint and paired contrasts
cell = defaultdict(list)
for m in METHODS:
    for r in primary[m]:
        cell[(m, int(r["group"]), r["acoustic"], r["snr"])].append(r["_e"])
groups = sorted({int(r["group"]) for r in rows})
ep = {m: {g: float(np.mean([np.mean(cell[(m, g, ac, s)]) for ac in REVERB for s in SNRS])) for g in groups} for m in METHODS}


def contrast(cand, base):
    b = np.array([ep[base][g] for g in groups]); c = np.array([ep[cand][g] for g in groups]); d = b - c
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(groups), size=(NBOOT, len(groups)))
    bd, bb, bc = d[idx].mean(1), b[idx].mean(1), c[idx].mean(1)
    rel = 1 - c.mean() / b.mean() if abs(b.mean()) >= ZERO else float("nan")
    rr = 1 - bc / bb if np.all(np.abs(bb) >= ZERO) else None
    return {"candidate": cand, "baseline": base, "n_groups": len(groups), "mae_baseline": float(b.mean()),
            "mae_candidate": float(c.mean()), "abs_reduction_deg": float(d.mean()), "rel_reduction": float(rel),
            "ci95_abs_reduction_deg": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
            "ci95_rel_reduction": None if rr is None else [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))],
            "between_group_sd_of_difference_deg": float(d.std(ddof=1)),
            "groups_candidate_better": int(np.sum(d > 0)), "groups_candidate_worse": int(np.sum(d < 0)),
            "diff_by_group": d.tolist(), "bootstrap": {"generator": "PCG64", "seed": SEED, "n": NBOOT, "interval": "percentile 2.5/97.5"}}


contrasts = {f"{c}_vs_{b}": contrast(c, b) for c, b in (("srp", "cc"), ("gcc", "cc"), ("srp", "gcc"))}
for k, c in contrasts.items():
    f = next(x for x in summ["contrasts"] if f"{x['candidate']}_vs_{x['baseline']}" == k)
    dev = max(abs(c["mae_baseline"] - f["mae_baseline"]), abs(c["mae_candidate"] - f["mae_candidate"]),
              abs(c["abs_reduction_deg"] - f["mean_diff_deg"]), abs(c["rel_reduction"] - f["rel_reduction"]),
              *[abs(x - y) for x, y in zip(c["ci95_abs_reduction_deg"], f["boot_ci95_diff_deg"])],
              *[abs(x - y) for x, y in zip(c["ci95_rel_reduction"] or [], f["boot_ci95_rel_reduction"] or [])],
              abs(c["between_group_sd_of_difference_deg"] - f["sd_diff_deg"]))
    check(f"{k}: MAEs, reductions, bootstrap CIs and SD equal frozen summary", dev < 1e-12, f"max dev {dev:.1e}")
for m in METHODS:
    f = summ["by_method_overall_noisy_reverb"][m]
    dev = max(abs(overall[m][k] - f[k]) for k in f)
    check(f"{m}: primary descriptive metrics equal frozen summary", dev < 1e-9, f"max dev {dev:.1e}")
dev = max(abs(cond[k][x] - v[x]) for k, v in summ["condition_table"].items() for x in v)
check("all condition-table metrics equal frozen summary", dev < 1e-9, f"{len(summ['condition_table'])} cells, max dev {dev:.1e}")
clean_ff = {m: float(np.mean([r["_e"] for r in rows if r["method"] == m and r["acoustic"] == "free" and r["snr"] == "clean"])) for m in METHODS}
check("clean free-field MAE equals frozen summary", max(abs(clean_ff[m] - summ["clean_freefield_mae"][m]) for m in METHODS) < 1e-12)

# ---------------------------------------------------------------- criteria (pre-registered, primary contrast C vs A)
p = contrasts["srp_vs_cc"]
degr = clean_ff["srp"] - clean_ff["cc"]
criteria = {
    "1_relative_reduction_ge_15pct": {"value": p["rel_reduction"], "threshold": 0.15, "met": p["rel_reduction"] >= 0.15},
    "2_absolute_reduction_ge_1deg": {"value": p["abs_reduction_deg"], "threshold": 1.0, "met": p["abs_reduction_deg"] >= 1.0},
    "3_ci95_lower_gt_0": {"value": p["ci95_abs_reduction_deg"][0], "threshold": 0.0, "met": p["ci95_abs_reduction_deg"][0] > 0},
    "4_clean_freefield_degradation_le_1deg": {"value": degr, "threshold": 1.0, "met": degr <= 1.0},
}
success = all(c["met"] for c in criteria.values())

# ---------------------------------------------------------------- acoustics, SNR, resources
conds = [(int(g["group"]), k, c) for g in man["groups"] for k, c in g["conditions"].items()]
acoustics = {"room_conditions": len(conds),
             "calibration_status": dict(__import__("collections").Counter(c["calibration_acceptance"]["status"] for _, _, c in conds)),
             "broadband_t30_rel_err_range": [min(c["rt60_summary"]["rel_err_median"] for _, _, c in conds),
                                             max(c["rt60_summary"]["rel_err_median"] for _, _, c in conds)],
             "truncated_channels": sum(c["rt60_summary"]["n_truncated"] for _, _, c in conds),
             "max_order_used": max(c["max_order"] for _, _, c in conds),
             "inband_valid_channels": [sum(c["inband_descriptors"]["n_valid"] for _, _, c in conds), sum(c["inband_descriptors"]["n_channels"] for _, _, c in conds)]}
for k in REVERB:
    cs = [c for _, kk, c in conds if kk == k]
    acoustics[k] = {"nominal_rt60_s": cs[0]["nominal_rt60_s"],
                    "broadband_t30_median_s_range": [min(c["realized_broadband_t30_median_s"] for c in cs), max(c["realized_broadband_t30_median_s"] for c in cs)],
                    "inband_t30_median_s_range": [min(c["inband_descriptors"]["inband_t30_median_s"] for c in cs), max(c["inband_descriptors"]["inband_t30_median_s"] for c in cs)],
                    "inband_drr_median_db_range": [min(c["inband_descriptors"]["inband_drr_median_db"] for c in cs), max(c["inband_descriptors"]["inband_drr_median_db"] for c in cs)]}
check("room calibration: every condition accepted (<= 5 %)", acoustics["calibration_status"] == {"accepted": len(conds)}, str(acoustics["calibration_status"]))
check("acoustic descriptors complete", acoustics["inband_valid_channels"][0] == acoustics["inband_valid_channels"][1] and acoustics["truncated_channels"] == 0)
check("reflection order <= 72", acoustics["max_order_used"] <= 72)
snr_dev = max(abs(float(r["snr_realized_inband_db"]) - float(r["snr_target_inband_db"])) for r in noisy)
check("realized in-band SNR within 0.05 dB of target", snr_dev <= 0.05, f"max dev {snr_dev:.1e} dB")
mon = json.loads((ROOT / "results/m3c/heldout_monitor.json").read_text()) if a.split == "heldout" else None
if mon:
    check("held-out resources: start >= 2 GiB, min >= 1 GiB, peak tree RSS <= 1024 MiB, exit 0, not killed",
          mon["available_gib_start"] >= 2 and mon["min_available_gib"] >= 1 and mon["peak_tree_rss_mib"] <= 1024 and mon["returncode"] == 0 and not mon["killed"])
bench = json.loads((ROOT / "results/bench/bench_m2a.json").read_text())
computational = {m: {"median_ms": d["median_ms"], "p95_ms": d["p95_ms"], "rtf_p95": d["rtf_p95"], "p95_le_25ms": d["p95_ms"] <= 25} for m, d in bench["methods"].items()}
bmon = json.loads((ROOT / "results/bench/monitor_m3b_bench.json").read_text())
computational["peak_tree_rss_mib"] = bmon["peak_tree_rss_mib"]
computational["accepted"] = all(computational[m]["p95_le_25ms"] for m in ("cc", "gcc", "srp")) and bmon["peak_tree_rss_mib"] <= 1024

context = {}
for s in ("dev", "val"):
    f = ROOT / "results" / s / "summary.json"
    if f.exists():
        c = json.loads(f.read_text())["contrasts"][0]
        context[s] = {"abs_reduction_deg": c["mean_diff_deg"], "rel_reduction": c["rel_reduction"], "ci95": c["boot_ci95_diff_deg"]}

out = {"split": a.split, "git_commit_of_run": man["git_commit"], "counts": {"observations": len({r['obs_id'] for r in rows}), "rows": len(rows),
       "noisy": exp_noisy, "noiseless": exp_clean, "primary_per_method": len(primary["cc"]), "groups": n_groups},
       "primary_endpoint_metrics": overall, "metrics_by_snr_reverberant": by_snr, "condition_table": cond,
       "group_endpoint": {m: {str(g): v for g, v in d.items()} for m, d in ep.items()}, "contrasts": contrasts,
       "clean_freefield_mae": clean_ff, "criteria": criteria, "experimental_success": success,
       "computational": computational, "acoustics": acoustics, "realized_snr_max_dev_db": snr_dev,
       "descriptive_context_not_confirmatory": context,
       "checks": [{"check": n, "pass": ok, "detail": d} for n, ok, d in checks]}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "final_statistics.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
lines = [f"{'PASS' if ok else 'FAIL'}  {n}  {d}" for n, ok, d in checks]
lines += ["", f"checks {len(checks)}  pass {sum(ok for _, ok, _ in checks)}  fail {sum(not ok for _, ok, _ in checks)}",
          "", "Primary contrast SRP-PHAT vs CC: " + json.dumps({k: p[k] for k in ("mae_baseline", "mae_candidate", "abs_reduction_deg", "rel_reduction", "ci95_abs_reduction_deg")}),
          "Criteria: " + json.dumps({k: v["met"] for k, v in criteria.items()}), f"Experimental success (all four): {success}",
          f"Computational acceptance: {computational['accepted']}"]
(OUT / "final_statistics_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("\n".join(lines))
raise SystemExit(0 if all(ok for _, ok, _ in checks) else 1)
