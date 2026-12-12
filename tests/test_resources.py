"""The approved resource policy cannot be silently loosened by configs, CLI flags or wrappers."""
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from ssl_doa import resources as RS
from ssl_doa import room as R
from ssl_doa import geometry as g

ROOT = Path(__file__).resolve().parents[1]


def test_policy_constants():
    assert (RS.MIN_AVAILABLE_START_GIB, RS.RAM_FLOOR_GIB, RS.RSS_LIMIT_GIB, RS.MAX_ORDER) == (2.0, 1.0, 1.0, 72)


@pytest.mark.parametrize("kw", [dict(ram_floor_gib=0.5, rss_limit_gib=1.0), dict(ram_floor_gib=1.0, rss_limit_gib=2.0),
                                dict(ram_floor_gib=1.0, rss_limit_gib=1.0, min_start_gib=1.5)])
def test_looser_limits_rejected(kw):
    with pytest.raises(RS.ResourceGateError):
        RS.check_limits(**kw)
    RS.check_limits(1.5, 0.5, 3.0)          # stricter is allowed


def test_room_order_cap_above_policy_rejected_before_any_simulation():
    mics = g.array_world_positions([2.0, 1.75, 1.3], 0.0)
    with pytest.raises(RS.ResourceGateError):
        R.simulate_room_condition((4.0, 3.5, 2.8), 0.15, mics, np.array([[3.0, 2.0, 1.3]]), max_order_cap=73)


@pytest.mark.parametrize("name", ["smoke.toml", "dev.toml"])
def test_shipped_configs_respect_policy(name):
    cfg = tomllib.loads((ROOT / "configs" / name).read_text())
    assert cfg["max_order_cap"] <= RS.MAX_ORDER
    assert all(v <= RS.MAX_ORDER for v in cfg["room_order"].values())


def test_enforce_start_refuses_high_order_when_threshold_unmet(monkeypatch):
    monkeypatch.setattr(RS, "available_gib", lambda: 1.9)
    with pytest.raises(RS.ResourceGateError):
        RS.enforce_start(45)
    assert RS.enforce_start(33) == 1.9      # low order may proceed


def test_pilot_refuses_loosened_threshold_and_orders_above_72():
    for extra in (["--orders", "45", "--min-available-gib", "1.5"], ["--orders", "73"]):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/room_order_pilot.py"), "--rt60", "0.5", *extra],
                           capture_output=True, text=True, timeout=120)
        assert p.returncode != 0 and "ResourceGateError" in p.stderr


def test_monitor_wrapper_refuses_looser_limits():
    p = subprocess.run([sys.executable, str(ROOT / "scripts/run_monitored.py"), "--monitor-out", "unused.json",
                        "--rss-limit-gib", "4", "--", sys.executable, "-c", "pass"], capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "ResourceGateError" in p.stderr and not Path("unused.json").exists()
