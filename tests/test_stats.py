"""Relative reduction definition, equal-weight group endpoint and paired bootstrap (no coverage sims)."""
import math

import numpy as np
import pytest

from ssl_doa import stats as S


def test_relative_reduction_definition():
    assert S.relative_reduction(8.0, 10.0) == pytest.approx(0.2)      # positive = improvement
    assert S.relative_reduction(12.0, 10.0) == pytest.approx(-0.2)
    assert math.isnan(S.relative_reduction(1.0, 0.0))                  # undefined for zero baseline


def _rows(values):
    rows = []
    for (m, g, a, s), errs in values.items():
        for e in errs:
            rows.append({"method": m, "group": g, "acoustic": a, "snr": s, "error_penalized_deg": e})
    return rows


def test_group_endpoint_weights_cells_equally():
    vals = {}
    for a in S.NOISY_REVERB:
        for s in S.NOISY_SNRS:
            vals[("cc", 0, a, s)] = [10.0] * 6
    vals[("cc", 0, "rt050", "-5")] = [90.0] * 6        # one bad cell
    ep = S.group_endpoint(_rows(vals), methods=("cc",))
    assert ep["cc"][0] == pytest.approx((7 * 10 + 90) / 8)


def test_group_endpoint_rejects_missing_cells():
    with pytest.raises(ValueError):
        S.group_endpoint(_rows({("cc", 0, "rt025", "20"): [1.0]}), methods=("cc",))


def test_paired_contrast_known_values_and_determinism():
    ep = {"cc": {g: 10.0 + g for g in range(8)}, "srp": {g: 8.0 + g for g in range(8)}}
    c = S.paired_contrast(ep, "srp", "cc", n_boot=2000)
    assert c["mean_diff_deg"] == pytest.approx(2.0)
    assert c["boot_ci95_diff_deg"] == pytest.approx([2.0, 2.0])         # constant difference
    assert c["rel_reduction"] == pytest.approx(1 - 11.5 / 13.5)
    rng = np.random.default_rng(0)
    ep2 = {"cc": {g: 10 + rng.normal() for g in range(8)}, "srp": {g: 9 + rng.normal() for g in range(8)}}
    a, b = S.paired_contrast(ep2, "srp", "cc"), S.paired_contrast(ep2, "srp", "cc")
    assert a["boot_ci95_diff_deg"] == b["boot_ci95_diff_deg"]
    assert a["boot_ci95_diff_deg"][0] <= a["mean_diff_deg"] <= a["boot_ci95_diff_deg"][1]
