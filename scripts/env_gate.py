"""Milestone 1 environment gate: interpreter, imports, minimal pyroomacoustics RIR, c, RT60, RAM.

Writes results/env_gate.json. Lightweight by design (single source, single mic, order <= 19).
"""
import json, platform, sys, time, importlib.metadata as md
from pathlib import Path

import numpy as np
import psutil

out = {"python": sys.version, "executable": sys.executable, "machine": platform.machine(),
       "platform": platform.platform()}
out["versions"] = {p: md.version(p) for p in
                   ["numpy", "scipy", "matplotlib", "pytest", "psutil", "pyroomacoustics", "Cython"]}
t0 = time.perf_counter()
import pyroomacoustics as pra  # noqa: E402
out["pra_import_s"] = time.perf_counter() - t0
out["pra_version_attr"] = pra.__version__

pra.constants.set("c", 343.0)
out["pra_constants"] = {k: pra.constants.get(k) for k in
                        ["c", "frac_delay_length", "rir_hpf_enable", "rir_hpf_fc"]}

# Fixture 1: low-order single-source smoke RIR.
room = pra.ShoeBox([6.0, 5.0, 3.0], fs=16000, materials=pra.Material(0.4), max_order=2,
                   ray_tracing=False, use_rand_ism=False, air_absorption=False)
room.add_source([2.0, 2.5, 1.4])
room.add_microphone_array(np.array([[4.0], [2.5], [1.4]]))
t0 = time.perf_counter(); room.compute_rir(); dt = time.perf_counter() - t0
h = np.asarray(room.rir[0][0])
gd = pra.constants.get("frac_delay_length") // 2
exp_idx = 2.0 / 343.0 * 16000 + gd
out["smoke_rir"] = {"room_c": float(room.c), "len": int(h.size), "argmax": int(np.argmax(np.abs(h))),
                    "expected_direct_index_float": exp_idx, "compute_s": dt,
                    "peak_value": float(h[np.argmax(np.abs(h))]), "expected_peak_1_over_4pi_r": 1 / (4 * np.pi * 2.0)}

# Fixture 2: RT60 measurement on a small, cheap room (single source/mic).
dims = [3.0, 2.5, 2.4]; rt_target = 0.10
e_abs, order = pra.inverse_sabine(rt_target, dims)
room = pra.ShoeBox(dims, fs=16000, materials=pra.Material(e_abs), max_order=order,
                   ray_tracing=False, use_rand_ism=False, air_absorption=False)
room.add_source([1.0, 1.2, 1.2]); room.add_microphone_array(np.array([[2.0], [1.3], [1.2]]))
t0 = time.perf_counter(); room.compute_rir(); dt = time.perf_counter() - t0
rt = room.measure_rt60(decay_db=30)
out["rt60_fixture"] = {"dims": dims, "rt60_target": rt_target, "e_absorption": float(e_abs), "max_order": int(order),
                       "compute_s": dt, "rir_len": int(np.asarray(room.rir[0][0]).size),
                       "pra_measure_rt60_T30": float(np.asarray(rt).ravel()[0]),
                       "rt60_theory_sabine": float(room.rt60_theory("sabine"))}
proc = psutil.Process()
mi = proc.memory_info()
vm = psutil.virtual_memory()
out["memory"] = {"process_rss_MiB": mi.rss / 2**20, "process_peak_wset_MiB": getattr(mi, "peak_wset", float("nan")) / 2**20,
                 "system_total_GiB": vm.total / 2**30, "system_available_GiB": vm.available / 2**30}
Path("results").mkdir(exist_ok=True)
Path("results/env_gate.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
