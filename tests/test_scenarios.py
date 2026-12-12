"""Deterministic generation, geometric validity, split lock and seed-namespace independence."""
import tomllib
from pathlib import Path

import numpy as np
import pytest

from ssl_doa.scenarios import make_group, validate_group

CFG = tomllib.loads(Path(__file__).resolve().parents[1].joinpath("configs/dev.toml").read_text())


def test_group_generation_is_deterministic():
    assert make_group(1, "dev", 3, CFG) == make_group(1, "dev", 3, CFG)


@pytest.mark.parametrize("gidx", range(20))
def test_groups_are_geometrically_valid_and_balanced(gidx):
    gr = make_group(CFG["root_seed"], "dev", gidx, CFG)
    assert validate_group(gr, CFG) == []
    assert sorted(gr["source_kind"]) == ["colored"] * 3 + ["flat"] * 3
    az = np.array(gr["azimuth_array_deg"])
    np.testing.assert_allclose(np.diff(np.sort(az)), 60.0, atol=1e-9)


def test_val_and_heldout_are_locked():
    for split in ("val", "heldout"):
        with pytest.raises(PermissionError):
            make_group(CFG["root_seed"], split, 0, CFG)


def test_former_config_bypass_no_longer_unlocks():
    cfg = dict(CFG, _allow_locked_split_for_tests_only=True)
    for split in ("val", "heldout"):
        with pytest.raises(PermissionError):
            make_group(CFG["root_seed"], split, 0, cfg)


def test_split_and_group_streams_differ():
    from ssl_doa.signals import seed_sequence
    # split independence shown on the seed-sequence keys only: no validation scenario is generated
    assert seed_sequence(CFG["root_seed"], "dev", "room", 0).spawn_key != seed_sequence(CFG["root_seed"], "val", "room", 0).spawn_key
    a = make_group(CFG["root_seed"], "dev", 0, CFG)
    assert a["dims"] != make_group(CFG["root_seed"], "dev", 1, CFG)["dims"]
    dims = {tuple(make_group(CFG["root_seed"], "dev", g, CFG)["dims"]) for g in range(8)}
    assert len(dims) == 8
