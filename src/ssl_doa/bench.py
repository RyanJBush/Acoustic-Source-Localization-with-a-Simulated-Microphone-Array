"""CPU latency benchmark (separate from accuracy evaluation).

Protocol: identical in-memory observations; warm-up calls; interleaved method order rotated per
observation and repetition; time.perf_counter_ns (monotonic, high resolution) around the full
per-method call (input validation + rfft front end + estimator); Localizer initialisation timed
separately; process memory read only before/after the timed loop (no tracing during timing).
Thread configuration must be set BEFORE numpy is imported (see scripts/bench.py).
"""
from __future__ import annotations

import os
import time

import numpy as np
import psutil

METHODS = ("cc", "gcc", "srp")


def time_call_ns(fn, *args) -> int:
    t0 = time.perf_counter_ns()
    fn(*args)
    return time.perf_counter_ns() - t0


def ns_to_ms(ns) -> np.ndarray:
    return np.asarray(ns, dtype=float) / 1e6


def run_benchmark(observations: list, reps: int = 5, warmup: int = 20, obs_duration_s: float = 0.5) -> dict:
    from .estimators import Localizer
    proc = psutil.Process()
    rss_before_init = proc.memory_info().rss / 2**20
    t0 = time.perf_counter_ns()
    loc = Localizer()
    init_ns = time.perf_counter_ns() - t0
    rss_after_init = proc.memory_info().rss / 2**20
    for i in range(warmup):
        for m in METHODS:
            loc.estimate(m, observations[i % len(observations)])
    lat = {m: [] for m in METHODS}
    raw = []                                   # (method, rep, observation, order_position, latency_ns)
    for rep in range(reps):
        for i, x in enumerate(observations):
            k = (rep + i) % len(METHODS)
            for pos, m in enumerate(METHODS[k:] + METHODS[:k]):
                t = time_call_ns(loc.estimate, m, x)
                lat[m].append(t); raw.append((m, rep, i, pos, int(t)))
    mi = proc.memory_info()
    out = {"threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "n_observations": len(observations), "reps": reps, "warmup_calls_per_method": warmup,
           "init_ms": init_ns / 1e6, "srp_table_init_ms": loc.srp.init_s * 1e3, "srp_table_mib": loc.srp.table_bytes / 2**20,
           "rss_before_init_mib": rss_before_init, "rss_after_init_mib": rss_after_init,
           "rss_end_mib": mi.rss / 2**20, "peak_wset_mib": getattr(mi, "peak_wset", float("nan")) / 2**20,
           "available_gib": psutil.virtual_memory().available / 2**30, "methods": {}}
    out["raw_records"] = raw
    out["raw_order"] = "rep-major, observation-minor; methods rotated by (rep + i) % 3"
    for m, v in lat.items():
        ms = ns_to_ms(v)
        out["methods"][m] = {"n": int(ms.size), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
                             "max_ms": float(ms.max()), "min_ms": float(ms.min()),
                             "rtf_median": float(np.median(ms) / (obs_duration_s * 1e3)),
                             "rtf_p95": float(np.percentile(ms, 95) / (obs_duration_s * 1e3))}
    return out
