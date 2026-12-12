"""End-to-end CLI smoke test and timing-instrumentation units (no sleep-based tolerances)."""
import json
import subprocess
import sys
import time

import numpy as np

from ssl_doa.bench import ns_to_ms, run_benchmark, time_call_ns


def test_cli_demo_runs_and_localizes():
    p = subprocess.run([sys.executable, "-m", "ssl_doa", "demo", "--seed", "1", "--azimuth", "200", "--snr", "20"],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    for m in ("cc", "gcc", "srp"):
        assert out["estimates"][m]["valid"] and out["estimates"][m]["error_deg"] < 2.0


def test_timing_units_and_monotonic_clock():
    assert ns_to_ms([1_500_000])[0] == 1.5
    t = [time.perf_counter_ns() for _ in range(1000)]
    assert all(b >= a for a, b in zip(t, t[1:]))
    ns = time_call_ns(sum, range(1000))
    assert isinstance(ns, int) and ns >= 0


def test_benchmark_structure_on_tiny_input():
    obs = [np.random.default_rng(i).standard_normal((4, 8000)) for i in range(2)]
    r = run_benchmark(obs, reps=1, warmup=1)
    for m in ("cc", "gcc", "srp"):
        d = r["methods"][m]
        assert d["n"] == 2 and 0 < d["median_ms"] < 10_000 and d["p95_ms"] >= d["min_ms"]
    assert r["srp_table_mib"] > 30
