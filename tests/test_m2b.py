"""Milestone 2B regression tests: calibration acceptance, per-RIR resource gate, split authorization,
zero-baseline statistics and in-band acoustic descriptors.  No high-order simulation is started and
no validation / held-out scenario is generated (authorization is tested on a throw-away git repo)."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ssl_doa import freeze as FZ
from ssl_doa import resources as RS
from ssl_doa import room as R
from ssl_doa import stats as S
from ssl_doa import geometry as g

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- calibration acceptance
def _summ(median, n=24, valid=None, trunc=0, target=0.5):
    return {"target_s": target, "n_channels": n, "n_valid": n if valid is None else valid, "n_truncated": trunc,
            "median_s": median}


def test_acceptance_within_5pct_accepts():
    a = R.calibration_acceptance(_summ(0.51), 0.5)
    assert a["status"] == "accepted" and a["warning"] is None


def test_acceptance_5_to_20pct_accepts_with_warning():
    a = R.calibration_acceptance(_summ(0.56), 0.5)
    assert a["status"] == "accepted_with_warning" and "CALIBRATION WARNING" in a["warning"]


@pytest.mark.parametrize("median", [0.61, 0.39, float("nan")])
def test_acceptance_beyond_20pct_stops(median):
    with pytest.raises(R.CalibrationError):
        R.calibration_acceptance(_summ(median), 0.5)


@pytest.mark.parametrize("kw", [dict(valid=23), dict(trunc=1)])
def test_acceptance_invalid_or_truncated_channel_stops(kw):
    with pytest.raises(R.CalibrationError):
        R.calibration_acceptance(_summ(0.5, **kw), 0.5)


def _fake_untruncated(ratio_of_e):
    calls = []

    def fake(dims, e_abs, order, rt60_target, mic_xyz, src_xyz, max_order_cap, escalate, max_steps, history):
        calls.append(e_abs)
        med = rt60_target * ratio_of_e(e_abs)
        history.append({"e_absorption": e_abs, "order": order, "n_truncated": 0, "median_t30_s": med, "compute_s": 0})
        spec = R.RoomSpec(tuple(dims), float(e_abs), int(order))
        return spec, {"rirs": [], "global_delay": 40}, [], _summ(med, target=rt60_target), order
    return fake, calls


MICS = g.array_world_positions([3.0, 2.5, 1.4], 0.0)
SRC = np.array([[4.5, 3.5, 1.4]])


def test_calibration_failure_after_max_iterations_stops(monkeypatch):
    fake, calls = _fake_untruncated(lambda e: 1.30)            # never converges, stays 30 % long
    monkeypatch.setattr(R, "_untruncated", fake)
    with pytest.raises(R.CalibrationError):
        R.simulate_room_condition((6, 5, 3), 0.5, MICS, SRC, 72, calibrate=True, start_order=45)
    assert len(calls) == 6                                       # all iterations used, then stop


def test_calibration_nonconvergent_within_20pct_warns(monkeypatch):
    fake, calls = _fake_untruncated(lambda e: 1.10)
    monkeypatch.setattr(R, "_untruncated", fake)
    rc = R.simulate_room_condition((6, 5, 3), 0.5, MICS, SRC, 72, calibrate=True, start_order=45)
    assert len(calls) == 6 and not rc["calibration_converged"] and rc["acceptance"]["status"] == "accepted_with_warning"


def test_calibration_converged_accepts(monkeypatch):
    fake, calls = _fake_untruncated(lambda e: 1.02)
    monkeypatch.setattr(R, "_untruncated", fake)
    rc = R.simulate_room_condition((6, 5, 3), 0.5, MICS, SRC, 72, calibrate=True, start_order=45)
    assert len(calls) == 1 and rc["acceptance"]["status"] == "accepted"


def test_truncation_at_order_limit_stops(monkeypatch):
    def always_truncated(*a, **k):
        raise R.OrderGateError("order 90 > cap 72")
    monkeypatch.setattr(R, "_untruncated", always_truncated)
    with pytest.raises(R.OrderGateError):
        R.simulate_room_condition((6, 5, 3), 0.5, MICS, SRC, 72, calibrate=True, start_order=45)


# ----------------------------------------------------------------------------- per-RIR resource gate
def _no_compute(monkeypatch):
    import pyroomacoustics as pra
    monkeypatch.setattr(pra.ShoeBox, "compute_rir", lambda self: (_ for _ in ()).throw(AssertionError("computed")))


def test_high_order_rir_refused_below_2gib(monkeypatch):
    _no_compute(monkeypatch)
    monkeypatch.setattr(RS, "available_gib", lambda: 1.9)
    with pytest.raises(RS.ResourceGateError):
        R.compute_rirs(R.RoomSpec((6.0, 5.0, 3.0), 0.3, 45), MICS, SRC)


def test_any_rir_refused_below_emergency_floor(monkeypatch):
    _no_compute(monkeypatch)
    monkeypatch.setattr(RS, "available_gib", lambda: 0.9)
    with pytest.raises(RS.ResourceGateError):
        R.compute_rirs(R.RoomSpec((6.0, 5.0, 3.0), 0.3, 5), MICS, SRC)


def test_gate_runs_before_every_rir_including_escalation(monkeypatch):
    """Escalation 21 -> 27 -> 34: the third computation (order 34 > 33) is refused at 1.9 GiB."""
    seen = []
    monkeypatch.setattr(RS, "available_gib", lambda: 1.9)
    real = RS.check_before_rir

    def spy(order):
        seen.append(order)
        return real(order)
    monkeypatch.setattr(RS, "check_before_rir", spy)

    def fake_compute_rirs(spec, mic, src, fs=16000, sequential_sources=True):
        RS.check_before_rir(spec.max_order)
        return {"rirs": [[np.zeros(10)] * 4], "global_delay": 40, "compute_s": 0.0}
    monkeypatch.setattr(R, "compute_rirs", fake_compute_rirs)
    monkeypatch.setattr(R, "rir_diagnostics", lambda *a, **k: [{"valid": True, "rt60_s": 0.5, "truncated": True}] * 4)
    with pytest.raises(RS.ResourceGateError):
        R.simulate_room_condition((6, 5, 3), 0.5, MICS, SRC, 72, start_order=21)
    assert seen == [21, 27, 34]


def test_demo_room_path_goes_through_gate(monkeypatch):
    _no_compute(monkeypatch)
    monkeypatch.setattr(RS, "available_gib", lambda: 0.5)
    from ssl_doa import cli
    with pytest.raises(RS.ResourceGateError):
        cli.main(["demo", "--acoustic", "rt025"])


def test_monitor_wrapper_refuses_start_below_threshold(tmp_path):
    out = tmp_path / "mon.json"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/run_monitored.py"), "--monitor-out", str(out),
                        "--min-start-gib", "100000", "--", sys.executable, "-c", "print('ran')"],
                       capture_output=True, text=True, timeout=120)
    rec = json.loads(out.read_text())
    assert p.returncode == 3 and rec["refused"] and "ran" not in p.stdout.splitlines()


def test_monitor_wrapper_rejects_looser_start_threshold(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "scripts/run_monitored.py"), "--monitor-out", str(tmp_path / "m.json"),
                        "--min-start-gib", "1.5", "--", sys.executable, "-c", "pass"], capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "ResourceGateError" in p.stderr


# ----------------------------------------------------------------------------- statistics
def test_zero_baseline_threshold():
    assert math.isnan(S.relative_reduction(1.0, 5e-10)) and math.isnan(S.relative_reduction(1.0, 0.0))
    assert S.relative_reduction(0.5, 1e-9) == pytest.approx(1 - 0.5 / 1e-9)
    assert math.isnan(S.relative_reduction(1.0, float("nan")))


def test_bootstrap_relative_ci_undefined_with_near_zero_baseline_resamples():
    ep = {"cc": {0: 0.0, 1: 0.0, 2: 2.0}, "srp": {0: 0.0, 1: 0.1, 2: 1.0}}
    r = S.paired_contrast(ep, "srp", "cc", n_boot=2000)
    assert r["boot_ci95_rel_reduction"] is None and r["boot_n_undefined_rel_resamples"] > 0
    assert "undefined" in r["boot_rel_ci_note"]
    assert all(math.isfinite(x) for x in r["boot_ci95_diff_deg"])       # absolute bootstrap unaffected


def test_bootstrap_unchanged_for_regular_baseline():
    ep = {"cc": {i: 4.0 + 0.1 * i for i in range(8)}, "srp": {i: 3.8 + 0.05 * i for i in range(8)}}
    r = S.paired_contrast(ep, "srp", "cc")
    assert r["boot_n_undefined_rel_resamples"] == 0 and r["boot_rel_ci_note"] is None
    assert all(math.isfinite(x) for x in r["boot_ci95_rel_reduction"])


# ----------------------------------------------------------------------------- in-band descriptors
def test_inband_descriptors_finite_on_exponential_decay():
    fs, gd, t60 = 16000, 40, 0.4
    rng = np.random.default_rng(0)
    n = int(1.0 * fs)
    t = np.arange(n) / fs
    h = rng.standard_normal(n) * 10 ** (-3 * t / t60)          # 60 dB energy decay in t60 seconds
    mic = np.array([[0.0, 0.0, 0.0]]); src = np.array([[0.0, 0.0, 0.0]])
    d = R.inband_descriptors([[np.r_[np.zeros(gd), h]]], mic, src, gd, fs)
    ch = d["channels"][0]
    assert ch["valid"] and d["n_valid"] == 1 and abs(ch["inband_t30_s"] / t60 - 1) < 0.1
    assert math.isfinite(ch["inband_drr_db"]) and d["definition"]["band_hz"] == [300.0, 1400.0]


def test_inband_descriptors_undefined_are_explicit():
    mic = np.array([[0.0, 0.0, 0.0]]); src = np.array([[1.0, 0.0, 0.0]])
    d = R.inband_descriptors([[np.zeros(1000)]], mic, src, 40)
    assert not d["channels"][0]["valid"] and d["channels"][0]["reason"] and math.isnan(d["channels"][0]["inband_t30_s"])
    assert d["inband_t30_median_s"] is None and d["undefined_reason"] == "no valid channel"


# ----------------------------------------------------------------------------- split authorization
def _git(root, *args):
    return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                          cwd=root, capture_output=True, text=True, check=True).stdout.strip()


VAL_TOML = 'split = "val"\nroot_seed = 1\ngroups = [0, 1]\n'


@pytest.fixture
def repo(tmp_path):
    """Throw-away repository shaped like the project (placeholder files only)."""
    files = ["src/ssl_doa/a.py", "configs/val.toml", "scripts/s.py", "tests/t.py", "docs/data.bin"] + \
        [f for fs in FZ.FIXED_FILES.values() for f in fs]
    for f in files:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x00\x01binary" if f.endswith(".bin") else
                      VAL_TOML.encode() if f == "configs/val.toml" else f"content of {f}\n".encode())
    _git(tmp_path, "init", "-q"); _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "frozen")
    return tmp_path


def _authorize(root, stage, evidence=(), override=None):
    inv = FZ.build_inventory(root, list(evidence))
    (root / "freeze").mkdir(exist_ok=True)
    man = root / "freeze" / f"{stage}_manifest.json"
    man.write_text(json.dumps(inv))
    rec = {"stage": stage, "freeze_commit": inv["git_head"], "manifest_path": f"freeze/{stage}_manifest.json",
           "manifest_sha256": FZ.file_hashes(man)["sha256_lf"], "approved_by": "independent reviewer (test)",
           "approval_reference": "test", "approved_on": "2026-12-11"}
    rec.update(override or {})
    (root / "freeze" / f"{stage}_authorization.json").write_text(json.dumps(rec))
    _git(root, "add", "-A"); _git(root, "commit", "-qm", f"{stage} authorization")
    return inv


def test_dev_always_permitted(repo):
    assert FZ.require_split_authorized("dev", repo) == []


@pytest.mark.parametrize("split", ["val", "heldout", "bogus"])
def test_locked_without_authorization(repo, split):
    with pytest.raises(FZ.SplitAuthorizationError):
        FZ.require_split_authorized(split, repo)


def test_val_permitted_with_valid_freeze1(repo):
    inv = _authorize(repo, "freeze1")
    assert not inv["missing"] and not inv["uncovered"] and inv["working_tree_clean"]
    assert FZ.require_split_authorized("val", repo)[0]["stage"] == "freeze1"
    with pytest.raises(FZ.SplitAuthorizationError):            # heldout still needs freeze2
        FZ.require_split_authorized("heldout", repo)


def test_refused_when_frozen_file_modified(repo):
    _authorize(repo, "freeze1")
    (repo / "src/ssl_doa/a.py").write_text("changed\n")
    with pytest.raises(FZ.SplitAuthorizationError, match="changed since freeze"):
        FZ.require_split_authorized("val", repo)


def test_refused_when_binary_frozen_file_modified(repo):
    inv = _authorize(repo, "freeze1", evidence=["docs/data.bin"])
    assert inv["files"]["docs/data.bin"]["hash_mode"] == "binary_raw" and inv["files"]["docs/data.bin"]["sha256_lf"] is None
    (repo / "docs/data.bin").write_bytes(b"\x00\x02binary")
    with pytest.raises(FZ.SplitAuthorizationError, match="changed since freeze"):
        FZ.require_split_authorized("val", repo)


def test_crlf_manifest_checkout_still_authorizes(repo):
    _authorize(repo, "freeze1")
    m = repo / "freeze/freeze1_manifest.json"
    m.write_bytes(m.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert FZ.require_split_authorized("val", repo)


def test_crlf_checkout_does_not_break_text_integrity(repo):
    _authorize(repo, "freeze1")
    p = repo / "scripts/s.py"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert FZ.require_split_authorized("val", repo)


@pytest.mark.parametrize("override,msg", [({"manifest_sha256": "0" * 64}, "SHA-256"),
                                          ({"freeze_commit": "1" * 40}, "not a clean"),
                                          ({"stage": "freeze2"}, "invalid record"),
                                          ({"approved_by": ""}, "invalid record")])
def test_refused_on_bad_record(repo, override, msg):
    _authorize(repo, "freeze1", override=override)
    with pytest.raises(FZ.SplitAuthorizationError, match=msg):
        FZ.require_split_authorized("val", repo)


def test_refused_when_manifest_incomplete(repo):
    (repo / "tests/new_untracked_then_tracked.py").write_text("x\n")
    _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "add")
    inv = FZ.build_inventory(repo)
    assert not inv["uncovered"]                         # globbed groups cover new tests automatically
    (repo / "pyproject.toml").unlink(); _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "rm")
    _authorize(repo, "freeze1")
    with pytest.raises(FZ.SplitAuthorizationError, match="not a clean, complete"):
        FZ.require_split_authorized("val", repo)


def test_real_repository_split_access_matches_freeze_records():
    """Publication-only correction (see docs/PROVENANCE.md). It replaces test_real_repository_val_and_heldout_locked,
    whose expectation (val and held-out locked) predates the authorized Freeze 1 and failed once Freeze 1 was applied.

    Stage-appropriate rule: a split is accessible exactly when every stage it requires has an authorization record
    that verifies; with any required record absent, access is refused. Held-out always requires Freeze 1 and Freeze 2.
    This public repository ships no records under freeze/ (the originals are in provenance/freeze_original/ and name
    private commits), so val and held-out must be refused here. The synthetic authorization tests above are unchanged.
    """
    assert FZ.REQUIRED_STAGES == {"dev": (), "val": ("freeze1",), "heldout": ("freeze1", "freeze2")}
    for split, stages in FZ.REQUIRED_STAGES.items():
        if all((FZ.REPO_ROOT / f"freeze/{s}_authorization.json").exists() for s in stages):
            FZ.require_split_authorized(split)          # records present: they must verify
        else:
            with pytest.raises(FZ.SplitAuthorizationError):
                FZ.require_split_authorized(split)


def test_cli_has_no_split_bypass_option():
    from ssl_doa import cli
    src = Path(cli.__file__).read_text()
    assert "allow_locked" not in src and "bypass" not in src.lower()


# ----------------------------------------------------------------------------- M2C freeze-integrity regressions
def _write_auth(root, stage, man_obj, **extra):
    (root / "freeze").mkdir(exist_ok=True)
    man = root / "freeze" / f"{stage}_manifest.json"
    man.write_text(json.dumps(man_obj))
    rec = {"stage": stage, "freeze_commit": man_obj.get("git_head") or _git(root, "rev-parse", "HEAD"),
           "manifest_path": f"freeze/{stage}_manifest.json", "manifest_sha256": FZ.file_hashes(man)["sha256_lf"],
           "approved_by": "test", "approval_reference": "test", "approved_on": "2026-12-11", **extra}
    (root / "freeze" / f"{stage}_authorization.json").write_text(json.dumps(rec))
    _git(root, "add", "-A"); _git(root, "commit", "-qm", f"{stage}")


def test_empty_manifest_rejected(repo):            # reproduces the reviewer's synthetic defect
    head = _git(repo, "rev-parse", "HEAD")
    _write_auth(repo, "freeze1", {"git_head": head, "working_tree_clean": True, "files": {}, "missing": [], "uncovered": []})
    with pytest.raises(FZ.SplitAuthorizationError, match="empty"):
        FZ.require_split_authorized("val", repo)


def test_incomplete_manifest_with_false_empty_lists_rejected(repo):
    inv = FZ.build_inventory(repo)
    inv["files"].pop("src/ssl_doa/a.py")               # stored missing/uncovered lists claim completeness
    _write_auth(repo, "freeze1", inv)
    with pytest.raises(FZ.SplitAuthorizationError, match="incomplete"):
        FZ.require_split_authorized("val", repo)


def test_recorded_hash_must_match_freeze_commit_blob(repo):
    inv = FZ.build_inventory(repo)
    p = repo / "scripts/s.py"
    p.write_text("changed after commit\n")             # forged: manifest hashes match the working copy only
    inv["files"]["scripts/s.py"].update(FZ.file_hashes(p))
    p.write_text("changed after commit\n")
    _write_auth(repo, "freeze1", inv)                    # commits the changed file too, but freeze_commit is older
    with pytest.raises(FZ.SplitAuthorizationError, match="blobs"):
        FZ.require_split_authorized("val", repo)


def test_unexpected_addition_under_frozen_dirs_rejected(repo):
    _authorize(repo, "freeze1")
    (repo / "src/ssl_doa/extra.py").write_text("x = 1\n")     # untracked addition
    with pytest.raises(FZ.SplitAuthorizationError, match="unexpected"):
        FZ.require_split_authorized("val", repo)


def test_uncommitted_authorization_rejected(repo):
    _authorize(repo, "freeze1")
    rec = repo / "freeze/freeze1_authorization.json"
    r = json.loads(rec.read_text()); r["approval_reference"] = "edited"; rec.write_text(json.dumps(r))
    with pytest.raises(FZ.SplitAuthorizationError, match="committed"):
        FZ.require_split_authorized("val", repo)


def test_missing_evidence_path_is_reported_missing(repo):
    inv = FZ.build_inventory(repo, ["docs/data.bin", "results/does_not_exist.json"])
    assert inv["missing"] == ["results/does_not_exist.json"] and "docs/data.bin" in inv["files"]


def test_freeze2_must_reference_freeze1(repo):
    _authorize(repo, "freeze1")
    _authorize(repo, "freeze2")                           # no freeze1_manifest_sha256 field
    with pytest.raises(FZ.SplitAuthorizationError, match="Freeze 1 manifest"):
        FZ.require_split_authorized("heldout", repo)


def test_freeze2_must_preserve_scientific_inventory(repo):
    _authorize(repo, "freeze1")
    f1 = json.loads((repo / "freeze/freeze1_authorization.json").read_text())["manifest_sha256"]
    (repo / "src/ssl_doa/a.py").write_text("changed between freezes\n")
    _git(repo, "add", "-A"); _git(repo, "commit", "-qm", "change")
    _authorize(repo, "freeze2", override={"freeze1_manifest_sha256": f1})
    with pytest.raises(FZ.SplitAuthorizationError):        # freeze1 integrity or lineage must fail
        FZ.require_split_authorized("heldout", repo)


def test_freeze2_valid_lineage_accepted(repo):
    _authorize(repo, "freeze1")
    f1 = json.loads((repo / "freeze/freeze1_authorization.json").read_text())["manifest_sha256"]
    _authorize(repo, "freeze2", override={"freeze1_manifest_sha256": f1})
    assert [r["stage"] for r in FZ.require_split_authorized("heldout", repo)] == ["freeze1", "freeze2"]


def test_supplied_config_must_equal_frozen_config(repo):
    import tomllib
    _authorize(repo, "freeze1")
    frozen = tomllib.loads(VAL_TOML)
    FZ.require_frozen_config("val", frozen, repo)          # identical: accepted
    FZ.require_frozen_config("dev", {"anything": 1}, repo)  # dev unaffected
    for bad in (dict(frozen, groups=[0]), dict(frozen, root_seed=2), dict(frozen, extra=True)):
        with pytest.raises(FZ.SplitAuthorizationError, match="differs"):
            FZ.require_frozen_config("val", bad, repo)


def test_benchmark_raw_records_complete_unique_and_rotated():
    from ssl_doa.bench import run_benchmark, METHODS
    obs = [np.random.default_rng(i).standard_normal((4, 8000)) for i in range(3)]
    r = run_benchmark(obs, reps=2, warmup=1)
    raw = r["raw_records"]
    keys = {(m, rep, o) for m, rep, o, _, _ in raw}
    assert len(raw) == len(keys) == 3 * 2 * 3
    assert all(pos == (METHODS.index(m) - (rep + o)) % 3 for m, rep, o, pos, _ in raw)
    assert all(r["methods"][m]["n"] == 6 for m in METHODS)
