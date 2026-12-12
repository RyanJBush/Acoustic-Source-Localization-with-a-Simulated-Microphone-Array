"""Latency benchmark entry point. Sets single-threaded BLAS/OpenMP BEFORE importing numpy."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import argparse, json, tomllib  # noqa: E402
from pathlib import Path  # noqa: E402

from ssl_doa.bench import run_benchmark  # noqa: E402
from ssl_doa.evaluate import iter_observations, new_timing  # noqa: E402
from ssl_doa.freefield import Layout  # noqa: E402
from ssl_doa.signals import BandEnergy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--groups", type=int, nargs="+", default=[0, 1])
ap.add_argument("--reps", type=int, default=20)   # protocol: 20 repetitions
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = tomllib.loads(Path(a.config).read_text())
cfg["groups"] = a.groups
cfg["include_noiseless"] = False
from ssl_doa.resources import Watchdog, check_order_cap, config_max_order, enforce_start  # noqa: E402
check_order_cap(int(cfg.get("max_order_cap", 0)))
avail0 = enforce_start(config_max_order(cfg))
wd = Watchdog().__enter__()
lay = Layout()
obs = [x for base, x, _ in iter_observations(cfg, [], new_timing(), BandEnergy(), lay, log=lambda *_: None)
       if base["acoustic"] != "free"]
res = run_benchmark(obs, reps=a.reps)
raw = res.pop("raw_records")
import csv  # noqa: E402
with open(Path(a.out).with_name(Path(a.out).stem + "_raw.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "rep", "observation", "order_position", "latency_ns"])
    w.writerows(raw)
res["config"] = a.config; res["groups"] = a.groups
wd.__exit__(None, None, None); res["watchdog"] = wd.record(); res["watchdog"]["available_gib_start"] = avail0
res["watchdog_note"] = "in-process memory watchdog polled every 0.1 s during observation generation and timing"
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({m: {k: round(v, 3) for k, v in d.items()} for m, d in res["methods"].items()}, indent=1))
print({k: res[k] for k in ("init_ms", "srp_table_mib", "rss_after_init_mib", "peak_wset_mib", "available_gib")})
