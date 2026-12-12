"""Independent numerical verification of experiment outputs for any split (dev / val / heldout).

Usage: python scripts/verify_dev_results.py --out NEW_DIR [--split dev|val|heldout] [--indir DIR]
         [--config CFG] [--bench-dir DIR]
--out is required and must be a new (non-existent or empty) directory, so verification never
overwrites earlier or frozen evidence.  Defaults: results/<split>, configs/<split>.toml, and
results/bench for the dev split only.
The PCG64 bootstrap (same algorithm and seed as ssl_doa.stats) is the authoritative numerical
check; the Mersenne-Twister bootstrap is reported as a descriptive sensitivity comparison only.
Expected counts per split follow from the config's groups G: 90G observations (72G noisy, 18G
noiseless), 360G rows, 48G primary rows per deployable method.

Does NOT import ssl_doa (no production stats / geometry code).  Reads results/dev/observations.csv,
manifest.json, summary.json and results/bench/bench_dev.json with its own parsers, recomputes
everything from full-precision data and compares.  Read-only: never writes into results/dev or
results/bench.  Output: results/m2a/verify/verify_output.{json,txt}.

Percentiles are recomputed with an own implementation of linear interpolation (Hyndman-Fan type 7,
the documented definition).  The bootstrap is re-implemented from the documented algorithm
(resample the 8 room groups with replacement, 10,000 resamples, seed 20261210, numpy PCG64
`integers(0, 8, (10000, 8))`, percentile 2.5/97.5) and additionally re-run with a pure-Python
Mersenne-Twister resampler (different RNG) as a Monte-Carlo tolerance check.
"""
import argparse
import csv
import itertools
import tomllib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("--split", default="dev", choices=["dev", "val", "heldout"])
_ap.add_argument("--indir")
_ap.add_argument("--config")
_ap.add_argument("--bench-dir", default=None)
_ap.add_argument("--out", required=True)
_a = _ap.parse_args()
SPLIT = _a.split
DEV = Path(_a.indir) if _a.indir else ROOT / f"results/{SPLIT}"
CFG = tomllib.loads(Path(_a.config or ROOT / f"configs/{SPLIT}.toml").read_text(encoding="utf-8"))
NG = len(CFG["groups"])
GROUPS = sorted(int(g) for g in CFG["groups"])
BENCH = Path(_a.bench_dir) if _a.bench_dir else (ROOT / "results/bench" if SPLIT == "dev" else None)
OUT = Path(_a.out)
if OUT.exists() and any(OUT.iterdir()):
    sys.exit(f"refusing to overwrite existing verification output in {OUT}; use a new directory")
C, FS, PENALTY = 343.0, 16000, 180.0
NOISY_AC, NOISY_SNR = ("rt025", "rt050"), ("20", "10", "0", "-5")
DEPLOYABLE = ("cc", "gcc", "srp")
TOL_EXACT = 1e-9        # recomputed vs stored, same formula, double precision
TOL_CSV5 = 6e-6         # values stored with 5 decimals (TDOA strings)
TOL_MC_DEG = 0.05       # different-RNG bootstrap CI endpoints

checks, discrepancies = [], []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    if not ok:
        discrepancies.append({"check": name, "detail": detail})


def close(a, b, tol=TOL_EXACT):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def pct(x, q):
    """Linear-interpolation percentile (type 7) -- own implementation."""
    s = sorted(x); n = len(s); h = (n - 1) * q / 100.0; lo = math.floor(h); hi = min(lo + 1, n - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def mean(x):
    x = list(x); return math.fsum(x) / len(x)


def circ(a, b):
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


# --------------------------------------------------------------------------- load
with open(DEV / "observations.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
man = json.loads((DEV / "manifest.json").read_text())
summ = json.loads((DEV / "summary.json").read_text())
bench = json.loads((BENCH / "bench_dev.json").read_text()) if BENCH else None
F = lambda r, k: float(r[k])

# --------------------------------------------------------------------------- 1 counts / structure
obs_ids = {r["obs_id"] for r in rows}
by_obs = defaultdict(list)
for r in rows:
    by_obs[r["obs_id"]].append(r)
first = {o: rs[0] for o, rs in by_obs.items()}
n_noisy = sum(1 for o, r in first.items() if r["snr"] != "clean")
n_clean = sum(1 for o, r in first.items() if r["snr"] == "clean")
check(f"rows == {360 * NG}", len(rows) == 360 * NG, str(len(rows)))
check(f"unique observations == {90 * NG}", len(obs_ids) == 90 * NG, str(len(obs_ids)))
check(f"noisy observations == {72 * NG}", n_noisy == 72 * NG, str(n_noisy))
check(f"noiseless observations == {18 * NG}", n_clean == 18 * NG, str(n_clean))
methods = sorted({r["method"] for r in rows})
check("methods == {cc,gcc,oracle,srp}", methods == ["cc", "gcc", "oracle", "srp"], str(methods))
pairs = Counter((r["obs_id"], r["method"]) for r in rows)
check("scenario x method rows unique", max(pairs.values()) == 1 and len(pairs) == 360 * NG, f"max dup {max(pairs.values())}")
ids_by_m = {m: sorted(r["obs_id"] for r in rows if r["method"] == m) for m in methods}
check("identical observation IDs across methods", all(ids_by_m[m] == ids_by_m["cc"] for m in methods))
check(f"all rows split == {SPLIT}", all(r["split"] == SPLIT for r in rows))
check(f"groups == config groups ({NG})", sorted({int(r["group"]) for r in rows}) == sorted(CFG["groups"]))
prim = {m: [r for r in rows if r["method"] == m and r["acoustic"] in NOISY_AC and r["snr"] in NOISY_SNR] for m in methods}
for m in DEPLOYABLE:
    check(f"primary rows {m} == {48 * NG}", len(prim[m]) == 48 * NG, str(len(prim[m])))
cells = Counter((r["group"], r["acoustic"], r["snr"]) for r in prim["cc"])
check(f"primary design balanced: {NG} groups x 8 cells x 6 directions", len(cells) == 8 * NG and set(cells.values()) == {6})
scen_cols = [k for k in rows[0] if k not in ("method", "valid", "azimuth_est_deg", "error_deg", "error_penalized_deg", "flags",
                                              "u_norm", "tdoa_est_samples", "tdoa_abs_err_mean_samples", "n_pairs_at_boundary")]
check("scenario columns identical across methods per observation",
      all(all(r[k] == rs[0][k] for k in scen_cols for r in rs) for rs in by_obs.values()))

# --------------------------------------------------------------------------- 2 geometry: true azimuth, exact TDOA
G = {g["group"]: g for g in man["groups"]}
pairs_idx = list(itertools.combinations(range(4), 2))
max_az, max_tdoa, max_az_man = 0.0, 0.0, 0.0
for o, r in first.items():
    g = G[int(r["group"])]; d = int(r["direction"])
    mics = np.array(g["mic_xyz"], float); src = np.array(g["source_xyz"][d], float)
    ctr = mics.mean(axis=0); ax = mics[1] - mics[0]
    psi = math.degrees(math.atan2(ax[1], ax[0]))
    az = (math.degrees(math.atan2(src[1] - ctr[1], src[0] - ctr[0])) - psi) % 360.0
    max_az = max(max_az, circ(az, F(r, "azimuth_true_deg")))
    max_az_man = max(max_az_man, circ(F(r, "azimuth_true_deg"), float(g["azimuth_array_deg"][d])))
    t = [math.dist(src, mics[i]) / C * FS for i in range(4)]
    exact = [t[i] - t[j] for i, j in pairs_idx]
    stored = [float(v) for v in r["tdoa_exact_samples"].split(";")]
    max_tdoa = max(max_tdoa, max(abs(a - b) for a, b in zip(exact, stored)))
check("true azimuth recomputed from manifest mic/source positions", max_az < 1e-9, f"max |diff| {max_az:.3e} deg")
check("true azimuth == manifest azimuth_array_deg", max_az_man < 1e-9, f"max |diff| {max_az_man:.3e} deg")
check("exact TDOA (spherical, tau_ij = t_i - t_j) recomputed", max_tdoa < TOL_CSV5, f"max |diff| {max_tdoa:.3e} samples")

# --------------------------------------------------------------------------- 3 circular errors and penalty
max_err, bad_pen, n_invalid = 0.0, 0, 0
for r in rows:
    valid = int(r["valid"])
    if valid:
        e = circ(F(r, "azimuth_est_deg"), F(r, "azimuth_true_deg"))
        max_err = max(max_err, abs(e - F(r, "error_deg")))
        bad_pen += F(r, "error_penalized_deg") != F(r, "error_deg")
        bad_pen += not (0.0 <= e <= 180.0)
    else:
        n_invalid += 1
        bad_pen += F(r, "error_penalized_deg") != PENALTY
check("circular error recomputed (valid rows)", max_err < 1e-9, f"max |diff| {max_err:.3e} deg")
check("penalty: valid -> error, invalid -> 180 deg", bad_pen == 0, f"{n_invalid} invalid rows, {bad_pen} violations")
check("invalid rows match summary.json list", n_invalid == len(summ["invalid"]), f"{n_invalid} vs {len(summ['invalid'])}")

# --------------------------------------------------------------------------- 4 primary endpoint, equal weighting
ep = {}
for m in methods:
    cell = defaultdict(list)
    for r in prim[m]:
        cell[(int(r["group"]), r["acoustic"], r["snr"])].append(F(r, "error_penalized_deg"))
    ep[m] = {g: mean(mean(cell[(g, a, s)]) for a in NOISY_AC for s in NOISY_SNR) for g in GROUPS}
max_ep = max(abs(ep[m][g] - summ["group_endpoint"][m][str(g)]) for m in methods for g in GROUPS)
check("group endpoints (equal weight over 8 cells) == summary.json", max_ep < 1e-9, f"max |diff| {max_ep:.3e} deg")
mae = {m: mean(ep[m].values()) for m in methods}
# equal weighting: with a balanced design the group-then-cell mean equals the pooled mean
for m in methods:
    check(f"equal weighting reduces to pooled mean for balanced design ({m})",
          close(mae[m], mean(F(r, "error_penalized_deg") for r in prim[m])), f"{mae[m]:.12f}")

# --------------------------------------------------------------------------- 5 descriptive metrics per method
desc = {}
for m in methods:
    e = [F(r, "error_penalized_deg") for r in prim[m]]
    d = {"n": len(e), "mae_deg": mean(e), "median_deg": pct(e, 50), "p90_deg": pct(e, 90), "p95_deg": pct(e, 95),
         "pct_within_5": 100 * sum(x <= 5 for x in e) / len(e), "pct_within_10": 100 * sum(x <= 10 for x in e) / len(e),
         "pct_over_30": 100 * sum(x > 30 for x in e) / len(e),
         "invalid_rate_pct": 100 * sum(1 - int(r["valid"]) for r in prim[m]) / len(e)}
    desc[m] = d
    ref = summ["by_method_overall_noisy_reverb"][m]
    bad = {k: (v, ref[k]) for k, v in d.items() if not close(float(v), float(ref[k]))}
    check(f"descriptive metrics {m} (mean, median, p90, p95, within-5/10, >30, invalid) == summary.json", not bad, str(bad))

# --------------------------------------------------------------------------- 6 contrasts, bootstrap
def contrast(cand, base, seed=20261210, n_boot=10000):
    b = [ep[base][g] for g in GROUPS]; c = [ep[cand][g] for g in GROUPS]
    d = [x - y for x, y in zip(b, c)]
    md = mean(d); sd = math.sqrt(math.fsum((x - md) ** 2 for x in d) / (NG - 1))
    rel = float("nan") if not abs(mean(b)) >= 1e-9 else 1 - mean(c) / mean(b)   # protocol zero-baseline threshold
    idx = np.random.default_rng(seed).integers(0, NG, size=(n_boot, NG))
    bd = [mean(d[i] for i in row) for row in idx.tolist()]
    bb = [mean(b[i] for i in row) for row in idx.tolist()]
    rr = None if any(not abs(x) >= 1e-9 for x in bb) else \
        [1 - mean(c[i] for i in row) / mean(b[i] for i in row) for row in idx.tolist()]
    rnd = random.Random(seed + 1)
    mt = [[rnd.randrange(NG) for _ in range(NG)] for _ in range(n_boot)]
    bd2 = [mean(d[i] for i in row) for row in mt]
    return {"candidate": cand, "baseline": base, "mae_baseline": mean(b), "mae_candidate": mean(c), "diff_by_group": d,
            "mean_diff_deg": md, "sd_diff_deg": sd, "rel_reduction": rel,
            "boot_ci95_diff_deg": [pct(bd, 2.5), pct(bd, 97.5)], "boot_ci95_rel_reduction": None if rr is None else [pct(rr, 2.5), pct(rr, 97.5)],
            "mt_boot_ci95_diff_deg": [pct(bd2, 2.5), pct(bd2, 97.5)]}

contr = {}
for k, (cand, base) in enumerate((("srp", "cc"), ("gcc", "cc"), ("srp", "gcc"))):
    v = contrast(cand, base); ref = summ["contrasts"][k]; contr[f"{cand}_vs_{base}"] = v
    assert ref["candidate"] == cand and ref["baseline"] == base
    for key in ("mae_baseline", "mae_candidate", "mean_diff_deg", "sd_diff_deg", "rel_reduction"):
        check(f"{cand} vs {base}: {key}", close(v[key], ref[key]), f"{v[key]!r} vs {ref[key]!r}")
    check(f"{cand} vs {base}: all {NG} paired group differences",
          all(close(x, y) for x, y in zip(v["diff_by_group"], ref["diff_by_group"])))
    for key in ("boot_ci95_diff_deg", "boot_ci95_rel_reduction"):
        same = (v[key] is None and ref[key] is None) or (v[key] is not None and ref[key] is not None and
                                                         all(close(x, y, 1e-12) for x, y in zip(v[key], ref[key])))
        check(f"{cand} vs {base}: {key} (same algorithm, same seed)", same,
              f"{v[key]} vs {ref[key]}")
    v["mt_sensitivity_descriptive"] = {   # not an acceptance gate
        "mt_ci": v["mt_boot_ci95_diff_deg"], "pcg64_ci": ref["boot_ci95_diff_deg"],
        "max_abs_endpoint_diff_deg": max(abs(x - y) for x, y in zip(v["mt_boot_ci95_diff_deg"], ref["boot_ci95_diff_deg"]))}

# Success criteria evaluated on this split's data (descriptive only unless the split is held-out)
pc = contr["srp_vs_cc"]
clean = {m: mean(F(r, "error_penalized_deg") for r in rows if r["method"] == m and r["snr"] == "clean" and r["acoustic"] == "free")
         for m in methods}
check("clean free-field MAE == summary.json", all(close(clean[m], summ["clean_freefield_mae"][m]) for m in methods))
for m in ("cc", "gcc", "srp"):   # approved engineering check (protocol §14): clean free-field MAE <= 0.5 deg
    check(f"engineering: clean free-field MAE {m} <= 0.5 deg", clean[m] <= 0.5, f"{clean[m]:.4f}")
criteria = {"rel_reduction_ge_15pct": pc["rel_reduction"] >= 0.15, "abs_reduction_ge_1deg": pc["mean_diff_deg"] >= 1.0,
            "ci_lower_gt_0": pc["boot_ci95_diff_deg"][0] > 0, "clean_freefield_degradation_le_1deg": clean["srp"] - clean["cc"] <= 1.0}

# --------------------------------------------------------------------------- 7 SNR consistency
noisy = [r for r in rows if r["snr"] != "clean" and r["method"] == "cc"]
dev_db = [abs(F(r, "snr_realized_inband_db") - F(r, "snr_target_inband_db")) for r in noisy]
check("SNR: realized in-band == target (max |dev| < 1e-6 dB)", max(dev_db) < 1e-6, f"max {max(dev_db):.3e} dB")
check("SNR: max |dev| == summary.json", close(max(dev_db), summ["snr_check"]["max_abs_dev_db"]))
check("SNR target labels consistent", all(float(r["snr"]) == F(r, "snr_target_inband_db") for r in noisy))

# --------------------------------------------------------------------------- 8 room calibration acceptance
cal = []
for g in man["groups"]:
    for cond, tgt in (("rt025", 0.25), ("rt050", 0.5)):
        c = g["conditions"][cond]; ch = c["channels"]
        vals = sorted(x["rt60_s"] for x in ch if x["valid"])
        med = pct(vals, 50); trunc = sum(bool(x["truncated"]) for x in ch)
        trunc_re = sum((not x["valid"]) or x["t_minus35_s"] > x["t_first_missing_s"] for x in ch)
        rel = med / tgt - 1
        cal.append({"group": g["group"], "condition": cond, "e": c["e_absorption"], "order": c["max_order"], "median_t30_s": med,
                    "rel_err": rel, "n_truncated": trunc, "within_5pct": abs(rel) <= 0.05, "within_20pct": abs(rel) <= 0.20,
                    "converged": c["calibration_converged"], "order_le_72": c["max_order"] <= 72})
        check(f"calibration g{g['group']} {cond}: median recomputed", close(med, c["rt60_summary"]["median_s"]))
        check(f"calibration g{g['group']} {cond}: truncation flags recomputed", trunc == trunc_re == 0, f"{trunc}/{trunc_re}")
        check(f"calibration g{g['group']} {cond}: |median/target-1| <= 20% (outer acceptance limit)", abs(rel) <= 0.20, f"{rel:+.4f}")
        acc = c.get("calibration_acceptance")   # absent in pre-M2B manifests (no warning branch existed)
        # 5 % = convergence target (accepted); 5-20 % = accepted with warning; > 20 % = stop
        want = "accepted" if abs(rel) <= 0.05 else "accepted_with_warning"
        check(f"calibration g{g['group']} {cond}: acceptance status consistent ({want})",
              (acc is None and abs(rel) <= 0.05) or (acc is not None and acc["status"] == want), f"{acc and acc['status']}")
        check(f"calibration g{g['group']} {cond}: all 24 channels valid", len(vals) == 24 == len(ch))

# --------------------------------------------------------------------------- 9 benchmark consistency (stored aggregates)
obs_ms = 500.0
for m, d in (bench["methods"].items() if bench else ()):
    check(f"bench {m}: RTF median == median_ms / 500 ms", close(d["rtf_median"], d["median_ms"] / obs_ms, 1e-6))
    check(f"bench {m}: RTF p95 == p95_ms / 500 ms", close(d["rtf_p95"], d["p95_ms"] / obs_ms, 1e-6))
    check(f"bench {m}: n == observations x reps", d["n"] == bench["n_observations"] * bench["reps"], f"{d['n']}")
    check(f"bench {m}: min <= median <= p95 <= max", d["min_ms"] <= d["median_ms"] <= d["p95_ms"] <= d["max_ms"])
raw_csv = BENCH / "bench_m2a_raw.csv" if BENCH else None
bench_raw = None
if raw_csv is None:
    pass   # benchmark is verified with the dev split only
elif raw_csv.exists():
    b2 = json.loads((BENCH / "bench_m2a.json").read_text())
    with open(raw_csv, newline="") as f:
        recs = list(csv.DictReader(f))
    n_obs, reps = int(b2["n_observations"]), int(b2["reps"])
    check("bench_m2a: protocol settings (96 observations, 20 warm-up, 20 reps)",
          n_obs == 96 and reps == 20 and b2["warmup_calls_per_method"] == 20, f"{n_obs}/{b2['warmup_calls_per_method']}/{reps}")
    keys = [(r["method"], int(r["rep"]), int(r["observation"])) for r in recs]
    check("bench_m2a: (method, rep, observation) combinations unique", len(set(keys)) == len(keys))
    expect = {(m, rp, o) for m in ("cc", "gcc", "srp") for rp in range(reps) for o in range(n_obs)}
    check(f"bench_m2a: complete, {3 * reps * n_obs} records = 3 x {reps * n_obs}", set(keys) == expect and len(recs) == len(expect))
    rot = all(int(r["order_position"]) == (("cc", "gcc", "srp").index(r["method"]) - (int(r["rep"]) + int(r["observation"]))) % 3
              for r in recs)
    check("bench_m2a: method order rotated by (rep + observation) % 3", rot)
    bench_raw = {}
    for m in ("cc", "gcc", "srp"):
        v = [int(r["latency_ns"]) / 1e6 for r in recs if r["method"] == m]
        mm = {"n": len(v), "median_ms": pct(v, 50), "p95_ms": pct(v, 95), "max_ms": max(v), "min_ms": min(v)}
        bench_raw[m] = mm
        ref = b2["methods"][m]
        check(f"bench_m2a {m}: aggregates recomputed from raw per-call records",
              all(close(mm[k], ref[k], 1e-9) for k in mm), str({k: (mm[k], ref[k]) for k in mm}))
        check(f"bench_m2a {m}: RTF p95 recomputed", close(ref["rtf_p95"], mm["p95_ms"] / obs_ms, 1e-6))
        check(f"computational acceptance {m}: p95 <= 25 ms", mm["p95_ms"] <= 25.0, f"{mm['p95_ms']:.3f} ms")
    wd = b2.get("watchdog", {})
    check("bench_m2a resources: start >= 2 GiB, min available >= 1 GiB, peak tree RSS <= 1 GiB, no kill",
          wd.get("available_gib_start", 0) >= 2.0 and wd.get("min_available_gib", 0) >= 1.0
          and wd.get("peak_tree_rss_mib", 1e9) <= 1024 and not wd.get("killed"), json.dumps(wd)[:200])
else:
    check("bench raw per-call records available", False,
          "bench_dev.json stores aggregates only; raw re-run (bench_m2a_raw.csv) not present")

# --------------------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
res = {"n_checks": len(checks), "n_pass": sum(c["pass"] for c in checks), "n_discrepancies": len(discrepancies),
       "tolerances": {"recomputed_exact_rel": TOL_EXACT, "csv_5_decimals_abs": TOL_CSV5, "bootstrap_same_seed_rel": 1e-12,
                      "bootstrap_other_rng_abs_deg": TOL_MC_DEG},
       "endpoint_mae_deg": mae, "descriptive_primary": desc, "contrasts": contr, "clean_freefield_mae": clean,
       "split": SPLIT, f"criteria_on_{SPLIT}_descriptive_only": criteria, "calibration": cal, "bench_raw_recomputed": bench_raw,
       "between_group_sd_endpoint": {m: math.sqrt(math.fsum((x - mae[m]) ** 2 for x in ep[m].values()) / (NG - 1)) for m in methods},
       "discrepancies": discrepancies, "checks": checks}
(OUT / "verify_output.json").write_text(json.dumps(res, indent=1))
lines = [f"checks {res['n_checks']}  pass {res['n_pass']}  discrepancies {res['n_discrepancies']}", ""]
lines += [f"{'PASS' if c['pass'] else 'FAIL'}  {c['check']}  {c['detail']}" for c in checks]
(OUT / "verify_output.txt").write_text("\n".join(lines) + "\n")
print(lines[0]); [print(l) for l in lines[2:] if l.startswith("FAIL")]
print("C vs A:", {k: pc[k] for k in ("mae_baseline", "mae_candidate", "mean_diff_deg", "rel_reduction", "boot_ci95_diff_deg")})
print(f"criteria on {SPLIT} (descriptive):", criteria)
sys.exit(0 if not discrepancies else 1)
