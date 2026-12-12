"""Regenerate the README figures from the machine-readable results (no simulation, no randomness).

Inputs:  results/heldout/{observations.csv,manifest.json}, results/final/final_statistics.json,
         results/bench/bench_m2a_raw.csv
Outputs: docs/figures/fig1_array_geometry.png ... fig6_error_ecdf.png

Usage:  python analysis/make_figures.py
Colours: categorical slots 1-3 (validated all-pairs for colour-vision deficiency); every series also
has a distinct marker or line style and a direct label, so colour is never the only cue.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, ORACLE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
M = {"cc": ("A: CC + LS", "#257de0", "o", "-"), "gcc": ("B: GCC-PHAT + LS", "#f47230", "s", "--"),
     "srp": ("C: SRP-PHAT", "#00b894", "^", "-.")}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})

rows = list(csv.DictReader(open(ROOT / "results/heldout/observations.csv", newline="", encoding="utf-8")))
for r in rows:
    r["e"] = float(r["error_penalized_deg"])
man = json.loads((ROOT / "results/heldout/manifest.json").read_text())
st = json.loads((ROOT / "results/final/final_statistics.json").read_text())


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1 geometry (held-out group 0)
g = man["groups"][0]
mic, src, c = np.array(g["mic_xyz"]), np.array(g["source_xyz"]), np.array(g["array_center"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.3})
L, W = g["dims"][0], g["dims"][1]
a1.add_patch(plt.Rectangle((0, 0), L, W, fill=False, ec=INK2, lw=1.5))
a1.plot(mic[:, 0], mic[:, 1], "o", color=INK, ms=3)
for i, (s, az, d) in enumerate(zip(src, g["azimuth_array_deg"], g["distance_m"])):
    a1.plot([c[0], s[0]], [c[1], s[1]], color=GRID, lw=1, zorder=1)
    a1.plot(*s[:2], "o", color="#257de0", ms=8, mec="white", mew=2, zorder=3)
    a1.annotate(f"S{i + 1}: {az:.0f}°, {d:.1f} m", s[:2], xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK)
a1.set(xlim=(-0.3, L + 0.3), ylim=(-0.3, W + 0.3), aspect="equal", xlabel="x (m)", ylabel="y (m)",
       title=f"Held-out room group 0 (top view), {L:.2f} × {W:.2f} × {g['dims'][2]:.2f} m")
a1.title.set_fontsize(10)
rel = (mic - c)[:, :2] * 100
a2.plot(rel[:, 0], rel[:, 1], "o", color=INK, ms=10, mec="white", mew=2)
for i, p in enumerate(rel):
    a2.annotate(f"mic {i + 1}", p, xytext=(8, -12 if p[1] < 0 else 6), textcoords="offset points", fontsize=9)
rot = np.deg2rad(g["array_rotation_deg"])
a2.annotate("", xy=(8 * np.cos(rot), 8 * np.sin(rot)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#257de0", lw=2))
a2.text(8.6 * np.cos(rot), 8.6 * np.sin(rot), "0° array axis", color=INK, fontsize=8, ha="center")
a2.add_patch(plt.Polygon(rel[[0, 1, 2, 3]], closed=True, fill=False, ec=INK2, lw=1, ls=":"))
a2.set(aspect="equal", xlim=(-11, 11), ylim=(-11, 11), xlabel="x offset (cm)", ylabel="y offset (cm)",
       title="Array: 4 mics, 8 cm square")
a2.title.set_fontsize(10)
save(fig, "fig1_array_geometry.png")

# ---------------------------------------------------------------- 2 MAE by method and acoustic condition (noisy SNRs)
ct = st["condition_table"]
conds = [("free", "Free field"), ("rt025", "RT60 0.25 s"), ("rt050", "RT60 0.50 s")]
snrs = ("20", "10", "0", "-5")
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.26
for j, m in enumerate(M):
    vals = [np.mean([ct[f"{m}|{a}|{s}"]["mae_deg"] for s in snrs]) for a, _ in conds]
    x = np.arange(len(conds)) + (j - 1) * (w + 0.02)
    ax.bar(x, vals, w, color=M[m][1], label=M[m][0], edgecolor="white", linewidth=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.08, f"{v:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(np.arange(len(conds)), [n for _, n in conds])
ax.set(ylabel="Mean absolute angular error (°)", title="Held-out MAE by acoustic condition (mean over SNR 20, 10, 0, −5 dB; 288 observations per bar)")
ax.title.set_fontsize(10)
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)
save(fig, "fig2_mae_by_condition.png")

# ---------------------------------------------------------------- 3 error vs SNR, per reverberation level
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
xs = [20, 10, 0, -5]
for ax, (a, name) in zip(axes, conds[1:]):
    for m in M:
        y = [ct[f"{m}|{a}|{s}"]["mae_deg"] for s in snrs]
        ax.plot(xs, y, color=M[m][1], marker=M[m][2], ls=M[m][3], lw=2, ms=8, mec="white", mew=1.5, label=M[m][0])
    ax.set(title=f"{name} (144 observations per point)", xlabel="Target in-band SNR (dB)", xticks=xs)
    ax.title.set_fontsize(10)
    ax.invert_xaxis()
axes[0].set_ylabel("Mean absolute angular error (°)")
axes[0].legend(loc="upper left")
save(fig, "fig3_error_vs_snr.png")

# ---------------------------------------------------------------- 4 paired room-group differences (primary contrast)
p = st["contrasts"]["srp_vs_cc"]
d = np.array(p["diff_by_group"])
order = np.argsort(d)
fig, ax = plt.subplots(figsize=(8, 4.2))
lo, hi = p["ci95_abs_reduction_deg"]
ax.axhspan(lo, hi, color="#257de0", alpha=0.12, lw=0)
ax.axhline(0, color=INK2, lw=1)
ax.axhline(p["abs_reduction_deg"], color="#257de0", lw=2)
ax.plot(np.arange(len(d)), d[order], "o", color="#257de0", ms=8, mec="white", mew=1.5)
ax.text(len(d) - 0.5, -1.3, f"mean {p['abs_reduction_deg']:+.3f}° (line)\n95% CI [{lo:+.3f}, {hi:+.3f}]° (band)", ha="right", fontsize=9, color=INK)
ax.set_xticks(np.arange(len(d)), [str(int(x)) for x in order], fontsize=7)
ax.set(xlabel="Held-out room group (sorted by difference)", ylabel="MAE(CC) − MAE(SRP-PHAT) (°)",
       title="Primary contrast per room group: positive = SRP-PHAT better (13 of 24 groups better, 11 worse)")
ax.title.set_fontsize(10)
ax.grid(axis="x", visible=False)
save(fig, "fig4_paired_group_difference.png")

# ---------------------------------------------------------------- 5 latency ECDF from the raw per-call records
lat = {m: [] for m in M}
for r in csv.DictReader(open(ROOT / "results/bench/bench_m2a_raw.csv", newline="")):
    lat[r["method"]].append(int(r["latency_ns"]) / 1e6)
fig, ax = plt.subplots(figsize=(8, 4.2))
for m in M:
    v = np.sort(lat[m])
    ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", color=M[m][1], ls=M[m][3], lw=2,
            label=f"{M[m][0]}: median {np.median(v):.2f} ms, p95 {np.percentile(v, 95):.2f} ms")
ax.axvline(25, color=INK, lw=1.5, ls=":")
ax.text(24, 0.08, "acceptance limit\np95 ≤ 25 ms", ha="right", fontsize=8, color=INK)
ax.set_xscale("log")
ax.set(xlim=(0.6, 30), ylim=(0, 1.01), xlabel="Per-call estimator latency (ms, log scale)", ylabel="Cumulative fraction of calls",
       title="Estimator latency: 1,920 timed calls per method (96 observations × 20 reps, single thread, i7-14650HX)")
ax.title.set_fontsize(10)
ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax.legend(loc="center", bbox_to_anchor=(0.6, 0.45), fontsize=8)
save(fig, "fig5_latency_ecdf.png")

# ---------------------------------------------------------------- 6 angular-error ECDF, primary endpoint observations
fig, ax = plt.subplots(figsize=(8, 4.2))
for m in M:
    e = np.sort([r["e"] for r in rows if r["method"] == m and r["acoustic"] in ("rt025", "rt050") and r["snr"] in snrs])
    ax.step(e, np.arange(1, e.size + 1) / e.size, where="post", color=M[m][1], ls=M[m][3], lw=2,
            label=f"{M[m][0]}: median {np.median(e):.2f}°, {np.mean(e <= 5) * 100:.1f}% ≤ 5°")
for t in (5, 10):
    ax.axvline(t, color=INK2, lw=1, ls=":")
ax.set(xlim=(0, 30), ylim=(0, 1.01), xlabel="Absolute angular error (°)", ylabel="Cumulative fraction of observations",
       title="Held-out angular-error distribution, reverberant noisy conditions (1,152 observations per method)")
ax.title.set_fontsize(10)
ax.legend(loc="lower right", fontsize=8)
save(fig, "fig6_error_ecdf.png")
