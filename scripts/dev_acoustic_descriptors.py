"""Per-room acoustic descriptors for the EXISTING dev run, from stored evidence only (Milestone 2B).

No simulation is run.  Sources:
  * results/dev/manifest.json: realized broadband T30 per channel (all 24 channels per room), from the
    RIRs that produced the dev observations.
  * results/m2a/acoustics/g{0,2,7}_{rt025,rt050}.json: in-band (300-1400 Hz) T30 and DRR from the
    M2A audit, i.e. the same filter / fit / DRR definitions as ssl_doa.room.inband_descriptors, at
    the configured (dev) order, for the audited source (4 channels).
The dev RIRs themselves were not retained, so in-band descriptors for the other 10 dev rooms are
reported as UNDEFINED with an explicit reason rather than re-simulated.  For validation and held-out
runs, evaluate.py computes the in-band descriptors from every room's RIRs at run time.
Descriptors are reporting only: they do not influence localization, calibration, configuration or
success criteria.
Output: results/m2b/acoustic_descriptors_dev.json (+ .txt table).
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m2b"


def main() -> int:
    man = json.loads((ROOT / "results/dev/manifest.json").read_text(encoding="utf-8"))
    rooms = []
    for g in man["groups"]:
        for cond, c in g["conditions"].items():
            bb = [ch["rt60_s"] for ch in c["channels"] if ch["valid"]]
            row = {"group": g["group"], "condition": cond, "nominal_rt60_s": c["rt60_summary"]["target_s"],
                   "realized_broadband_t30_median_s": statistics.median(bb), "broadband_n_channels": len(bb),
                   "inband_t30_median_s": None, "inband_drr_median_db": None, "inband_n_channels": 0,
                   "inband_source": None, "inband_undefined_reason": None}
            f = ROOT / f"results/m2a/acoustics/g{g['group']}_{cond}.json"
            if f.is_file():
                a = json.loads(f.read_text(encoding="utf-8"))
                assert a["configured_order"] == c["max_order"] and abs(a["e_absorption"] - c["e_absorption"]) < 1e-12
                pm = a["orders"][str(a["configured_order"])]["per_mic"]
                t30 = [m["inband_butter"]["t30_s"] for m in pm if m["inband_butter"]["t30_s"] == m["inband_butter"]["t30_s"]]
                drr = [m["drr_inband_db"] for m in pm]
                row.update(inband_t30_median_s=statistics.median(t30) if t30 else None,
                           inband_drr_median_db=statistics.median(drr), inband_n_channels=len(t30),
                           inband_source=f"M2A audit, source {a['source']}, order {a['configured_order']}")
                if not t30:
                    row["inband_undefined_reason"] = "no valid in-band T30 channel"
            else:
                row["inband_undefined_reason"] = "dev RIRs not retained; not re-simulated (M2B: no additional simulations)"
            rooms.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"definition": "in-band: Butterworth design order 4, 300-1400 Hz, sosfiltfilt, 0.2 s zero pad; Schroeder T30 "
                         "-5..-35 dB from the direct-path sample; DRR = +-2.5 ms around gd + round(t_dir*fs) vs rest "
                         "(band-passed RIR). Broadband: same T30 fit on the unfiltered RIR.",
           "reporting_only": True, "n_rooms": len(rooms),
           "n_rooms_inband_defined": sum(r["inband_t30_median_s"] is not None for r in rooms), "rooms": rooms}
    (OUT / "acoustic_descriptors_dev.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    fmt = lambda v, p: "undefined" if v is None else f"{v:.{p}f}"
    lines = ["group cond   nominal  broadband_T30  inband_T30  inband_DRR_dB  note"]
    lines += [f"{r['group']:>5} {r['condition']}  {r['nominal_rt60_s']:.2f}     {r['realized_broadband_t30_median_s']:.3f}"
              f"          {fmt(r['inband_t30_median_s'], 3):>9}   {fmt(r['inband_drr_median_db'], 2):>9}      "
              f"{r['inband_source'] or r['inband_undefined_reason']}" for r in rooms]
    (OUT / "acoustic_descriptors_dev.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
