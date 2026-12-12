"""Command-line interface.

  python -m ssl_doa demo [--seed 1] [--azimuth 60] [--acoustic free|rt025] [--snr 10]
  python -m ssl_doa run --config configs/smoke.toml --out results/smoke
  python -m ssl_doa summarize --dir results/smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np


def _demo(a) -> int:
    from . import geometry as G
    from .estimators import Localizer
    from .freefield import Layout, simulate_freefield
    from .signals import BandEnergy, make_rng, make_source, mix_at_inband_snr
    lay = Layout()
    center = np.array([3.0, 2.5, 1.4])
    mics = G.array_world_positions(center, 0.0)
    src_xyz = np.r_[center[:2] + 2.0 * G.unit_vector(a.azimuth), center[2]]
    src = make_source("flat", lay.n_total, lay.fs, make_rng(a.seed, "dev", "diagnostic", 900))
    if a.acoustic == "free":
        clean, _ = simulate_freefield(src, src_xyz, mics, lay)
    else:
        from .room import room_observation, simulate_room_condition
        rc = simulate_room_condition((6.0, 5.0, 3.0), 0.25, mics, src_xyz[None], max_order_cap=40)
        clean = room_observation(src, rc["rirs"][0], lay, rc["global_delay"])
    x, info = mix_at_inband_snr(clean, make_rng(a.seed, "dev", "diagnostic", 901).standard_normal(clean.shape),
                                a.snr, BandEnergy())
    loc = Localizer()
    out = {"true_azimuth_deg": a.azimuth, "acoustic": a.acoustic, "snr_inband_db": info["snr_realized_inband_db"],
           "estimates": {}}
    for m in ("cc", "gcc", "srp"):
        e = loc.estimate(m, x)
        out["estimates"][m] = {"azimuth_deg": e.azimuth_deg, "valid": e.valid, "flags": e.flags,
                               "error_deg": float(G.circular_error_deg(e.azimuth_deg, a.azimuth)) if e.valid else None}
    e = loc.oracle(G.exact_tdoa(src_xyz, mics))
    out["estimates"]["oracle"] = {"azimuth_deg": e.azimuth_deg, "valid": e.valid}
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ssl_doa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--azimuth", type=float, default=60.0)
    d.add_argument("--acoustic", choices=["free", "rt025"], default="free")
    d.add_argument("--snr", type=float, default=10.0)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        return _demo(a)
    if a.cmd == "run":
        from .evaluate import run_experiment
        from .stats import summarize
        from .resources import Watchdog, check_order_cap, config_max_order, enforce_start
        cfg = tomllib.loads(Path(a.config).read_text())
        check_order_cap(int(cfg.get("max_order_cap", 0)))
        avail0 = enforce_start(config_max_order(cfg))
        with Watchdog() as wd:
            meta = run_experiment(cfg, a.out)
        rec = wd.record(); rec["available_gib_start"] = avail0
        (Path(a.out) / "watchdog.json").write_text(json.dumps(rec, indent=1))
        summ = summarize(a.out)
        print(json.dumps({"n_observations": meta["n_observations"], "run_wall_s": meta["run_wall_s"],
                          "peak_wset_mib": meta["peak_wset_mib"],
                          "clean_freefield_mae": summ.get("clean_freefield_mae"),
                          "snr_check": summ["snr_check"], "n_invalid_rows": len(summ["invalid"])}, indent=1))
        return 0
    if a.cmd == "summarize":
        from .stats import summarize
        summarize(a.dir)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
