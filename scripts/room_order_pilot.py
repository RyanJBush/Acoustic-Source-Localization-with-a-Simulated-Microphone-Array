"""Room-order pilot: runtime, memory and RT60 (T30) diagnostics versus image-source order.

Each configuration runs in a FRESH subprocess; the parent polls it every 50 ms and records the
worker's peak RSS and the minimum system available RAM, killing the worker if RSS > --rss-limit-gib
or available RAM < --ram-floor-gib.  High orders (> --low-order-max) are not started unless at least
--min-available-gib (default 2.0, policy minimum) is available; orders > 72 need --authorize-above-72.  Every channel's (decimated) energy-decay curve is kept.

Examples:
  python scripts/room_order_pilot.py --rt60 0.50 --orders 45 55 66 83
  python scripts/room_order_pilot.py --rt60 0.50 --orders 66 --geometry dev:3
  python scripts/room_order_pilot.py --rt60 0.50 --orders 66 --geometry dev:3 --calibrate
"""
import argparse
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
REF_DIMS = (6.0, 5.0, 3.0)
REF_CENTER = np.array([3.0, 2.5, 1.4])


def geometry(spec: str):
    """'ref' -> fixed 6x5x3 reference room; 'dev:G' -> dev group G (dims, mics, first source)."""
    from ssl_doa import geometry as g
    if spec == "ref":
        return REF_DIMS, g.array_world_positions(REF_CENTER, 0.0), \
            np.array([np.r_[REF_CENTER[:2] + 2.0 * g.unit_vector(30.0), REF_CENTER[2]]])
    from ssl_doa.scenarios import make_group
    cfg = tomllib.loads((ROOT / "configs/dev.toml").read_text())
    gr = make_group(cfg["root_seed"], "dev", int(spec.split(":")[1]), cfg)
    return tuple(gr["dims"]), np.array(gr["mic_xyz"]), np.array(gr["source_xyz"][:1])


def worker(rt60, order, geom, calibrate):
    t0 = time.perf_counter()
    import pyroomacoustics as pra
    from ssl_doa import room as R
    t_import = time.perf_counter() - t0
    proc = psutil.Process()
    rss0 = proc.memory_info().rss / 2**20
    dims, mics, srcs = geometry(geom)
    e_abs, sab_order = pra.inverse_sabine(rt60, list(dims))
    cal_hist = []
    if calibrate:  # Eyring-exponent update on measured T30 at this fixed order (see room.simulate_room_condition)
        import math
        for _ in range(6):
            spec = R.RoomSpec(tuple(dims), float(e_abs), int(order))
            out = R.compute_rirs(spec, mics, srcs)
            summ = R.summarize_rt60(R.rir_diagnostics(spec, mics, srcs, out["rirs"], out["global_delay"]), rt60)
            cal_hist.append({"e_absorption": float(e_abs), "median_t30_s": summ["median_s"]})
            if abs(summ["median_s"] / rt60 - 1) <= 0.05:
                break
            e_abs = min(max(1 - math.exp(-(-math.log(1 - e_abs)) * summ["median_s"] / rt60), 0.01), 0.99)
    spec = R.RoomSpec(tuple(float(d) for d in dims), float(e_abs), int(order))
    out = R.compute_rirs(spec, mics, srcs, sequential_sources=True)
    rss1 = proc.memory_info().rss / 2**20
    rows = R.rir_diagnostics(spec, mics, srcs, out["rirs"], out["global_delay"], keep_edc=True)
    pra_t30 = [float(pra.experimental.measure_rt60(out["rirs"][s][m], fs=16000, decay_db=30))
               for s in range(len(srcs)) for m in range(len(mics))]
    mi = proc.memory_info()
    return {"geometry": geom, "dims": list(dims), "mic_xyz": mics.tolist(), "source_xyz": srcs.tolist(),
            "rt60_target_s": rt60, "sabine_e_absorption": float(pra.inverse_sabine(rt60, list(dims))[0]),
            "e_absorption": float(e_abs), "calibrated": calibrate, "calibration_history": cal_hist,
            "sabine_order": int(sab_order), "max_order": int(order), "import_s": t_import,
            "compute_rir_s": out["compute_s"], "rss_after_import_mib": rss0, "rss_after_compute_mib": rss1,
            "peak_wset_mib": getattr(mi, "peak_wset", float("nan")) / 2**20,
            "rir_len_max": int(max(h.size for hs in out["rirs"] for h in hs)),
            "summary": R.summarize_rt60(rows, rt60), "pra_measure_rt60_T30": pra_t30, "channels": rows}


def run_monitored(cmd, rss_limit_gib, ram_floor_gib, result_file: Path):
    # Worker output goes to FILES, never pipes: a large JSON on a pipe the parent is not draining
    # deadlocks the worker (observed in Milestone 1 before this fix).
    errf = open(result_file.with_suffix(".stderr.txt"), "w")
    p = subprocess.Popen(cmd + ["--result-file", str(result_file)], stdout=subprocess.DEVNULL, stderr=errf)
    ps = psutil.Process(p.pid)
    peak_rss, min_avail, killed = 0.0, float("inf"), None
    while p.poll() is None:
        try:
            # Windows venv python.exe is a launcher: the interpreter is a CHILD process, so sum the tree.
            tree = [ps] + ps.children(recursive=True)
            rss = 0
            for q in tree:
                try:
                    rss += q.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak_rss = max(peak_rss, rss / 2**30)
        except psutil.NoSuchProcess:
            break
        min_avail = min(min_avail, psutil.virtual_memory().available / 2**30)
        if peak_rss > rss_limit_gib or min_avail < ram_floor_gib:
            killed = f"peak_rss={peak_rss:.2f}GiB min_available={min_avail:.2f}GiB"
            p.kill()
            break
        time.sleep(0.05)
    p.wait()
    errf.close()
    err = result_file.with_suffix(".stderr.txt").read_text()
    out = result_file.read_text() if p.returncode == 0 and result_file.exists() else ""
    return p.returncode, out, err, {"monitor_peak_rss_mib": peak_rss * 1024, "monitor_min_available_gib": min_avail,
                                    "killed": killed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rt60", type=float, required=True)
    ap.add_argument("--orders", type=int, nargs="+", required=True)
    ap.add_argument("--geometry", default="ref")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default="results/room_pilot")
    ap.add_argument("--result-file", default=None)
    ap.add_argument("--low-order-max", type=int, default=33)
    ap.add_argument("--min-available-gib", type=float, default=2.0)
    ap.add_argument("--authorize-above-72", default=None, help="written authorization reference for orders > 72")
    ap.add_argument("--ram-floor-gib", type=float, default=1.0)
    ap.add_argument("--rss-limit-gib", type=float, default=1.0)
    a = ap.parse_args()
    if a.worker:
        Path(a.result_file).write_text(json.dumps(worker(a.rt60, a.orders[0], a.geometry, a.calibrate)))
        return
    from ssl_doa.resources import check_limits, check_order_cap
    check_limits(a.ram_floor_gib, a.rss_limit_gib, a.min_available_gib)
    check_order_cap(max(a.orders), a.authorize_above_72)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for order in a.orders:
        avail = psutil.virtual_memory().available / 2**30
        if order > a.low_order_max and avail < a.min_available_gib:
            print(f"STOP: order {order} needs >= {a.min_available_gib} GiB available; have {avail:.2f} GiB")
            sys.exit(3)
        t0 = time.perf_counter()
        cmd = [sys.executable, __file__, "--worker", "--rt60", str(a.rt60), "--orders", str(order),
               "--geometry", a.geometry] + (["--calibrate"] if a.calibrate else [])
        tag = a.geometry.replace(":", "")
        f = outdir / f"{tag}_rt{int(a.rt60 * 100):03d}_order{order:03d}{'_cal' if a.calibrate else ''}.json"
        rc, out, err, mon = run_monitored(cmd, a.rss_limit_gib, a.ram_floor_gib, f)
        if mon["killed"]:
            print(f"STOP: worker killed by monitor ({mon['killed']}) at order {order}")
            sys.exit(4)
        if rc != 0:
            print(err[-3000:])
            raise SystemExit(f"worker failed (order {order})")
        res = json.loads(out)
        res.update(mon, wall_s=time.perf_counter() - t0, available_gib_before=avail)
        f.write_text(json.dumps(res, indent=1))
        f.with_suffix(".stderr.txt").unlink(missing_ok=True)
        s = res["summary"]
        ch = res["channels"]
        print(f"{a.geometry} rt60={a.rt60} order={order:3d} e={res['e_absorption']:.3f} compute={res['compute_rir_s']:.3f}s "
              f"peakRSS(mon)={mon['monitor_peak_rss_mib']:.0f}MiB minAvail={mon['monitor_min_available_gib']:.2f}GiB "
              f"T30med={s['median_s']:.3f} ({s['rel_err_median']:+.1%}) trunc={s['n_truncated']}/{s['n_channels']} "
              f"pass={s['pass']} t35max={max(c['t_minus35_s'] for c in ch):.3f}s "
              f"tmissMin={min(c['t_first_missing_s'] for c in ch):.3f}s")


if __name__ == "__main__":
    main()
