"""Regression: the room-order pilot's monitored subprocess must not deadlock on large output and
must measure the interpreter process (Windows venv python.exe is a launcher with a child)."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.room
ROOT = Path(__file__).resolve().parents[1]


def test_monitored_worker_returns_large_result_and_real_rss(tmp_path):
    spec = importlib.util.spec_from_file_location("pilot", ROOT / "scripts/room_order_pilot.py")
    pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)
    out_file = tmp_path / "r.json"
    cmd = [sys.executable, str(ROOT / "scripts/room_order_pilot.py"), "--worker", "--rt60", "0.25",
           "--orders", "25", "--geometry", "ref"]
    rc, out, err, mon = pilot.run_monitored(cmd, rss_limit_gib=1.0, ram_floor_gib=0.1, result_file=out_file)
    assert rc == 0, err
    assert len(out) > 4096                        # larger than the ~4 KiB default Windows anonymous-pipe buffer
    import json; res = json.loads(out)
    assert res["channels"] and "edc_db" in res["channels"][0]
    assert mon["monitor_peak_rss_mib"] > 50       # interpreter (not just the launcher) is measured
    assert mon["killed"] is None
