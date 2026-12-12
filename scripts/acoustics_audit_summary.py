"""Summarize results/m2a/acoustics/*.json into summary.json + a representative EDC figure."""
import glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("results/m2a/acoustics")
out = {"filter": json.loads((D / "filter_own_t30.json").read_text()), "rooms": []}
for f in sorted(glob.glob(str(D / "g*_rt*.json"))):
    r = json.loads(Path(f).read_text()); od = sorted(r["orders"], key=int); top = od[-1]; cfg = str(r["configured_order"])
    tgt = 0.25 if r["condition"] == "rt025" else 0.5
    pm = lambda n: r["orders"][n]["per_mic"]
    a = lambda n, k, s=None: np.array([m[k][s] if s else m[k] for m in pm(n)])
    rec = {"group": r["group"], "condition": r["condition"], "source": r["source"], "e_absorption": r["e_absorption"],
           "configured_order": r["configured_order"], "orders": [int(o) for o in od], "target_s": tgt,
           "t30_broadband_median_s": float(np.median(a(cfg, "broadband", "t30_s"))),
           "t30_inband_butter_median_s": float(np.median(a(cfg, "inband_butter", "t30_s"))),
           "t30_inband_brickwall_median_s": float(np.median(a(cfg, "inband_brickwall", "t30_s"))),
           "t20_inband_median_s": float(np.median(a(cfg, "inband_butter", "t20_s"))),
           "edt_inband_median_s": float(np.median(a(cfg, "inband_butter", "edt_s"))),
           "r2_t30_min_broadband": float(a(cfg, "broadband", "r2_t30").min()),
           "r2_t30_min_inband": float(a(cfg, "inband_butter", "r2_t30").min()),
           "drr_inband_median_db": float(np.median(a(cfg, "drr_inband_db"))),
           "truncation_margin_min_s": float((a(cfg, "t_first_missing_s_order_n1") - a(cfg, "broadband", "t_minus35_s")).min()),
           "n_mics_with_earlier_higher_order_arrival": int(np.sum(a(cfg, "t_first_missing_s_orders_n1_to_n40") < a(cfg, "t_first_missing_s_order_n1") - 1e-12)),
           "convergence_vs_top": {n: {"max_rel_dE_broadband": float(np.max(np.abs(a(n, "energy_broadband") / a(top, "energy_broadband") - 1))),
                                      "max_rel_dE_inband": float(np.max(np.abs(a(n, "energy_inband") / a(top, "energy_inband") - 1))),
                                      "max_rel_dT30_broadband": float(np.max(np.abs(a(n, "broadband", "t30_s") / a(top, "broadband", "t30_s") - 1))),
                                      "max_rel_dT30_inband": float(np.max(np.abs(a(n, "inband_butter", "t30_s") / a(top, "inband_butter", "t30_s") - 1))),
                                      "max_abs_dDRR_db": float(np.max(np.abs(a(n, "drr_inband_db") - a(top, "drr_inband_db"))))}
                                  for n in od[:-1]},
           "watchdog": r["watchdog"]}
    out["rooms"].append(rec)
(D / "summary.json").write_text(json.dumps(out, indent=1))

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (g, cond) in zip(axs, [(0, "rt025"), (7, "rt025"), (7, "rt050")]):
    r = json.loads((D / f"g{g}_{cond}.json").read_text()); m0 = r["orders"][str(r["configured_order"])]["per_mic"][0]
    for key, lab in (("broadband", "broadband"), ("inband_butter", "300-1400 Hz (Butterworth)")):
        d = m0[key]; ax.plot(d["edc_t"], d["edc_db"], label=f"{lab}: T30 {d['t30_s']:.3f} s")
    ax.axhline(-5, ls=":", c="k", lw=0.8); ax.axhline(-35, ls=":", c="k", lw=0.8)
    ax.axvline(m0["t_first_missing_s_order_n1"], ls="--", c="r", lw=0.8, label=f"first missing (order {r['configured_order']+1})")
    ax.set_title(f"dev group {g} {cond}, source {r['source']}, mic 1, order {r['configured_order']}"); ax.set_xlabel("time since emission (s)")
    ax.set_ylim(-60, 2); ax.set_xlim(0, 0.6); ax.legend(fontsize=7)
axs[0].set_ylabel("Schroeder EDC (dB)")
fig.tight_layout(); fig.savefig(D / "edc_representative.png", dpi=110)
print(json.dumps([{k: v for k, v in x.items() if k not in ("convergence_vs_top", "watchdog", "orders")} for x in out["rooms"]], indent=0)[:2500])
