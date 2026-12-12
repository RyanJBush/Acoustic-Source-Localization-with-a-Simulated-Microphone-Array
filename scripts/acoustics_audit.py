"""Milestone 2A room-acoustics audit (development split only).

For a bounded subset of dev rooms (groups 0, 2, 7; both RT60 conditions; ONE source per room =
the source with the smallest truncation margin in the dev pilot) and the CALIBRATED absorption
recorded in results/dev/manifest.json, recompute RIRs at the configured order and at a ladder of
higher orders (never above the policy maximum 72; geometry and absorption held fixed) and report:

  * broadband T30 and in-band (300-1400 Hz) T30, T20, EDT, fit r^2 (-5..-35 dB),
  * in-band filter: zero-phase Butterworth band-pass (scipy sosfiltfilt, design order 4 => 8th-order
    magnitude), RIR zero-padded by 0.2 s before filtering so the filter ring-down is integrated;
    filter's own T30 reported (must be << room T30); brick-wall rfft mask variant as a sensitivity check,
  * RIR energy (broadband / in-band), direct-to-reverberant ratio (in-band, direct = +-2.5 ms),
    and relative changes versus the highest order computed,
  * truncation-detector check: earliest arrival among orders N+1..N+40 vs order N+1 alone.

Each (group, condition) runs in a fresh subprocess with the resources.Watchdog; the parent refuses
to start unless >= 2 GiB is available and monitors the worker's process tree.
Usage: python scripts/acoustics_audit.py --out results/m2a/acoustics
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FS = 16000
BAND = (300.0, 1400.0)
LADDER = {"rt025": [None, 42, 54, 72], "rt050": [45, 57, 72]}   # None = configured dev order
GROUPS = [0, 2, 7]


def edc_metrics(h, i0, gd, fs=FS):
    e = h[i0:] ** 2
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10 * np.log10(np.maximum(edc / edc[0], 1e-300))
    t = (np.arange(i0, h.size) - gd) / fs

    def fit(lo, hi):
        a = np.nonzero(edc_db <= lo)[0]; b = np.nonzero(edc_db <= hi)[0]
        if a.size == 0 or b.size == 0 or b[0] <= a[0] + 2:
            return float("nan"), float("nan"), float("nan")
        sl = slice(a[0], b[0] + 1)
        A = np.column_stack([t[sl], np.ones(sl.stop - sl.start)])
        coef, *_ = np.linalg.lstsq(A, edc_db[sl], rcond=None)
        r = edc_db[sl] - A @ coef
        r2 = 1 - float(np.sum(r ** 2)) / float(np.sum((edc_db[sl] - edc_db[sl].mean()) ** 2))
        return float(-60 / coef[0]) if coef[0] < 0 else float("nan"), r2, float(t[b[0]])
    t30, r2_30, t35 = fit(-5, -35)
    t20, r2_20, _ = fit(-5, -25)
    edt, _, _ = fit(0, -10)
    step = max(1, edc_db.size // 300)
    return {"t30_s": t30, "r2_t30": r2_30, "t20_s": t20, "r2_t20": r2_20, "edt_s": edt, "t_minus35_s": t35,
            "edc_min_db": float(edc_db[-2]), "edc_t": t[::step].round(5).tolist(), "edc_db": edc_db[::step].round(3).tolist()}


def bandpass(h, kind, pad_s=0.2):
    from scipy import signal as sps
    x = np.concatenate([h, np.zeros(int(pad_s * FS))])
    if kind == "butter":
        sos = sps.butter(4, BAND, btype="bandpass", fs=FS, output="sos")
        return sps.sosfiltfilt(sos, x)
    n = 1 << int(np.ceil(np.log2(x.size * 2)))
    X = np.fft.rfft(x, n); f = np.fft.rfftfreq(n, 1 / FS)
    X[(f < BAND[0]) | (f > BAND[1])] = 0
    return np.fft.irfft(X, n)[:x.size]


def filter_own_t30():
    imp = np.zeros(int(0.4 * FS)); imp[int(0.1 * FS)] = 1.0
    y = bandpass(imp, "butter", pad_s=0.0)
    return edc_metrics(y, int(0.1 * FS) - 200, 0)["t30_s"]


def worker(group, cond, out_file):
    sys.path.insert(0, str(ROOT / "src"))
    from ssl_doa import room as R
    from ssl_doa.resources import Watchdog
    man = json.loads((ROOT / "results/dev/manifest.json").read_text())
    gr = next(g for g in man["groups"] if g["group"] == group)
    c = gr["conditions"][cond]
    mics = np.array(gr["mic_xyz"]); srcs = np.array(gr["source_xyz"])
    margins = {}
    for ch in c["channels"]:
        margins.setdefault(ch["source"], []).append(ch["t_first_missing_s"] - ch["t_minus35_s"])
    k = min(margins, key=lambda s: min(margins[s]))
    src = srcs[k:k + 1]
    e = float(c["e_absorption"]); n_cfg = int(c["max_order"])
    orders = sorted({n_cfg if o is None else o for o in LADDER[cond]} | {n_cfg})
    res = {"group": group, "condition": cond, "source": int(k), "e_absorption": e, "configured_order": n_cfg,
           "dims": gr["dims"], "dev_min_margin_s": float(min(margins[k])), "orders": {}}
    with Watchdog() as wd:
        for n in orders:
            spec = R.RoomSpec(tuple(gr["dims"]), e, n)
            out = R.compute_rirs(spec, mics, src)
            gd = out["global_delay"]
            per_mic = []
            for m in range(len(mics)):
                h = out["rirs"][0][m]
                t_dir = float(np.linalg.norm(src[0] - mics[m])) / 343.0
                i0 = int(round(t_dir * FS))
                hb = bandpass(h, "butter"); hw = bandpass(h, "brickwall")
                i_dir = gd + int(round(t_dir * FS)); w = int(0.0025 * FS)
                e_dir = float(np.sum(hb[max(0, i_dir - w):i_dir + w] ** 2)); e_tot_b = float(np.sum(hb ** 2))
                d_miss = [R.min_image_distance(spec.dims, src[0], mics[m], n + j) for j in range(1, 41)]
                bb = edc_metrics(h, i0, gd); ib = edc_metrics(hb, i0, gd); iw = edc_metrics(hw, i0, gd)
                per_mic.append({
                    "mic": m, "rir_len": int(h.size),
                    "energy_broadband": float(np.sum(h ** 2)), "energy_inband": e_tot_b,
                    "drr_inband_db": 10 * math.log10(e_dir / max(e_tot_b - e_dir, 1e-300)),
                    "t_first_missing_s_order_n1": d_miss[0] / 343.0,
                    "t_first_missing_s_orders_n1_to_n40": min(d_miss) / 343.0,
                    "argmin_extra_order": int(np.argmin(d_miss)) + 1,
                    "broadband": bb, "inband_butter": ib,
                    "inband_brickwall": {kk: iw[kk] for kk in ("t30_s", "r2_t30", "t20_s", "t_minus35_s")},
                })
                if m > 0:   # keep EDC curves for mic 0 only (compact evidence)
                    for d in (per_mic[-1]["broadband"], per_mic[-1]["inband_butter"]):
                        d.pop("edc_t"); d.pop("edc_db")
            res["orders"][str(n)] = {"compute_s": out["compute_s"], "per_mic": per_mic}
            del out
    res["watchdog"] = wd.record()
    Path(out_file).write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3)
    ap.add_argument("--out", default="results/m2a/acoustics")
    a = ap.parse_args()
    if a.worker:
        worker(int(a.worker[0]), a.worker[1], a.worker[2]); return
    sys.path.insert(0, str(ROOT / "src"))
    from ssl_doa.resources import enforce_start, tree_rss_bytes, available_gib, RSS_LIMIT_GIB, RAM_FLOOR_GIB
    import psutil
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    for g in GROUPS:
        for cond in ("rt025", "rt050"):
            avail0 = enforce_start(72)
            f = out / f"g{g}_{cond}.json"
            t0 = time.perf_counter()
            p = subprocess.Popen([sys.executable, __file__, "--worker", str(g), cond, str(f)],
                                 stdout=subprocess.DEVNULL, stderr=open(out / f"g{g}_{cond}.stderr.txt", "w"))
            ps = psutil.Process(p.pid); peak, mn = 0.0, avail0
            while p.poll() is None:
                try:
                    peak = max(peak, tree_rss_bytes(ps) / 2**30)
                except psutil.NoSuchProcess:
                    break
                mn = min(mn, available_gib())
                if peak > RSS_LIMIT_GIB or mn < RAM_FLOOR_GIB:
                    for q in ps.children(recursive=True):
                        q.kill()
                    p.kill(); raise SystemExit(f"STOP resource policy: peak {peak:.2f} GiB, available {mn:.2f} GiB")
                time.sleep(0.05)
            if p.wait() != 0:
                raise SystemExit(f"worker failed g{g} {cond}: " + (out / f"g{g}_{cond}.stderr.txt").read_text()[-2000:])
            (out / f"g{g}_{cond}.stderr.txt").unlink(missing_ok=True)
            rec = {"group": g, "condition": cond, "available_gib_start": avail0, "min_available_gib": mn,
                   "peak_tree_rss_mib": peak * 1024, "wall_s": time.perf_counter() - t0}
            log.append(rec); print(json.dumps(rec))
    (out / "monitor_log.json").write_text(json.dumps(log, indent=1))
    (out / "filter_own_t30.json").write_text(json.dumps({"butterworth_bandpass_own_t30_s": filter_own_t30()}))


if __name__ == "__main__":
    main()
