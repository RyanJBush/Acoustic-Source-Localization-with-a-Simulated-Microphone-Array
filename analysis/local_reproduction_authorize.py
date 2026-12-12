"""Create LOCAL-REPRODUCTION freeze records so the locked val / held-out splits can be re-simulated in a clone.

The original Freeze 1 and Freeze 2 authorizations (provenance/freeze_original/) name commits in the private
experimental repository that are not part of this public history, so they cannot verify here. This helper
applies the same audited mechanism (ssl_doa.freeze) to the current public commit:

  1. on a new local branch, inventory the clean working tree and commit freeze/freeze1_{manifest,authorization}.json;
  2. inventory again with the Freeze 2 evidence list taken from the original Freeze 2 manifest, and commit
     freeze/freeze2_{manifest,authorization}.json, referencing the local Freeze 1 manifest.

Both records say approved_by = "LOCAL REPRODUCTION - not an independent approval". A re-simulation produced this
way is NOT the original confirmatory run; the confirmatory outputs are results/heldout/. Nothing under src/,
configs/, scripts/ or tests/ is modified. Never push the branch this creates.

Usage:  python analysis/local_reproduction_authorize.py [--branch local-reproduction]
Undo:   git switch -  &&  git branch -D local-reproduction
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_doa import freeze as FZ  # noqa: E402

LABEL = "LOCAL REPRODUCTION - not an independent approval"


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def write_stage(stage: str, evidence: list[str], extra: dict) -> dict:
    inv = FZ.build_inventory(ROOT, evidence)
    if not inv["working_tree_clean"] or inv["missing"] or inv["uncovered"]:
        sys.exit(f"{stage}: tree not clean or inventory incomplete "
                 f"(missing {inv['missing'][:3]}, uncovered {inv['uncovered'][:3]})")
    (ROOT / FZ.FREEZE_DIR).mkdir(exist_ok=True)
    man = ROOT / FZ.FREEZE_DIR / f"{stage}_manifest.json"
    man.write_text(json.dumps(inv, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    rec = {"stage": stage, "freeze_commit": inv["git_head"], "manifest_path": f"{FZ.FREEZE_DIR}/{stage}_manifest.json",
           "manifest_sha256": FZ.file_hashes(man)["sha256_lf"], "approved_by": LABEL,
           "approval_reference": "analysis/local_reproduction_authorize.py (re-simulation only; not confirmatory)",
           "approved_on": datetime.date.today().isoformat(), **extra}
    (ROOT / FZ.FREEZE_DIR / f"{stage}_authorization.json").write_text(
        json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    git("add", FZ.FREEZE_DIR)
    git("-c", "user.name=local-reproduction", "-c", "user.email=local-reproduction@example.invalid",
        "commit", "-q", "-m", f"{stage}: {LABEL}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--branch", default="local-reproduction")
    a = ap.parse_args()
    if git("status", "--porcelain"):
        sys.exit("working tree must be clean")
    if (ROOT / FZ.FREEZE_DIR).exists():
        sys.exit(f"{FZ.FREEZE_DIR}/ already exists; refusing to overwrite")
    original = json.loads((ROOT / "provenance/freeze_original/freeze2_manifest.json").read_text(encoding="utf-8"))
    evidence2 = sorted(f for f, h in original["files"].items() if h["group"] == FZ.EVIDENCE_GROUP)
    git("switch", "-q", "-c", a.branch)
    rec1 = write_stage("freeze1", [], {})
    write_stage("freeze2", evidence2, {"freeze1_manifest_sha256": rec1["manifest_sha256"],
                                       "freeze1_commit": rec1["freeze_commit"]})
    for split in ("val", "heldout"):
        FZ.require_split_authorized(split, ROOT)
    print(f"branch {a.branch}: local-reproduction Freeze 1 and Freeze 2 verify; val and held-out may now be "
          "re-simulated, e.g.\n  python scripts/run_monitored.py --monitor-out <dir>/monitor.json -- "
          "python -m ssl_doa run --config configs/heldout.toml --out <dir>\n"
          "Needs >= 2 GiB free RAM. The result is a re-simulation, not the confirmatory run.")


if __name__ == "__main__":
    main()
