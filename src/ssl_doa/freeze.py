"""Freeze manifests and split authorization (Milestone 2B).

Split access:
  * dev      -> always permitted.
  * val      -> requires a valid Freeze 1 authorization.
  * heldout  -> requires valid Freeze 1 AND Freeze 2 authorizations.

An authorization is a JSON record `freeze/<stage>_authorization.json` (stage = freeze1 | freeze2) that
names the frozen commit and the LF-normalised SHA-256 of the committed manifest `freeze/<stage>_manifest.json`.
Granting access therefore adds files under freeze/ only; it never modifies frozen scientific source
code or configuration (freeze/ is outside the manifest's coverage).  Verification checks:
  1. the record has all required fields and the right stage;
  2. the manifest file's LF-normalised SHA-256 equals the record's manifest_sha256;
  3. the manifest was generated on a clean tree, at the record's freeze_commit, with no missing or
     uncovered files (stored lists), AND coverage is recomputed independently from the freeze
     commit's tree: every tracked file under src/, configs/, scripts/, tests/ plus the fixed
     environment/protocol files must be listed (empty or incomplete manifests are rejected);
  4. freeze_commit exists and is an ancestor of (or equal to) the current HEAD;
  5. every recorded hash equals the hash of the freeze commit's git blob (LF-normalised for text,
     raw for binary);
  6. every listed file currently has its frozen hash, and no file has been added under the frozen
     directories (tracked or untracked, not ignored);
  7. the authorization record and manifest are committed and unmodified;
  8. Freeze 2 names the accepted Freeze 1 manifest and preserves its scientific inventory.
For val/heldout, the configuration actually supplied must equal the frozen configs/<split>.toml at
the freeze commit (require_frozen_config).
There is no configuration flag or CLI option that bypasses this check.  Tests exercise the permitted
path against a throw-away git repository, never against the real repository's val/heldout splits.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FREEZE_DIR = "freeze"
REQUIRED_STAGES = {"dev": (), "val": ("freeze1",), "heldout": ("freeze1", "freeze2")}
EVIDENCE_GROUP = "referenced_evidence"
RECORD_FIELDS = ("stage", "freeze_commit", "manifest_path", "manifest_sha256", "approved_by",
                 "approval_reference", "approved_on")

TEXT_SUFFIXES = {".py", ".toml", ".txt", ".md", ".json", ".csv", ".cfg", ".in", ".ini", ".yml", ".yaml"}
TEXT_NAMES = {".gitattributes", ".gitignore"}
COVERED_DIRS = ("src/", "configs/", "scripts/", "tests/")
FIXED_FILES = {
    "environment": ["requirements.in", "requirements-lock.txt", "pip-freeze.txt", "pyproject.toml",
                    ".gitattributes", ".gitignore"],
    "protocol_and_method_docs": ["docs/PROTOCOL.md", "docs/FREEZE1_MANIFEST_PROPOSED.md", "docs/MATH.md",
                                 "docs/ACOUSTICS_AUDIT_M2A.md", "README.md"],
}


class SplitAuthorizationError(PermissionError):
    pass


# ----------------------------------------------------------------------------- hashing
def is_text(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES


def file_hashes(path: Path, data: bytes | None = None) -> dict:
    """Raw-byte SHA-256 for every file; additionally an LF-normalised SHA-256 for text files.
    Integrity comparisons use sha256_lf for text (CRLF/LF checkouts agree) and sha256_raw for binaries.
    `data` hashes given bytes (e.g. a git blob) under the naming convention of `path`."""
    b = Path(path).read_bytes() if data is None else data
    out = {"bytes": len(b), "sha256_raw": hashlib.sha256(b).hexdigest()}
    if is_text(Path(path)):
        out.update(hash_mode="text_lf_normalized", sha256_lf=hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest())
    else:
        out.update(hash_mode="binary_raw", sha256_lf=None)
    return out


def _compare_key(h: dict) -> str:
    return h["sha256_lf"] if h["hash_mode"] == "text_lf_normalized" else h["sha256_raw"]


def _rel(root: Path, p: Path) -> str:
    return str(p.relative_to(root)).replace("\\", "/")


def manifest_groups(root: Path = REPO_ROOT) -> dict:
    root = Path(root)
    glob = lambda d, pat: sorted(_rel(root, p) for p in (root / d).glob(pat) if p.is_file())
    return {"source": glob("src/ssl_doa", "*.py"), "configs": glob("configs", "*.toml"),
            "scripts": glob("scripts", "*.py"), "tests": glob("tests", "*.py"), **FIXED_FILES}


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def build_inventory(root: Path = REPO_ROOT, evidence: list[str] = ()) -> dict:
    root = Path(root)
    groups = manifest_groups(root)
    if evidence:
        ev = []
        missing_ev = []
        for s in evidence:
            p = root / s
            found = [_rel(root, q) for q in (sorted(p.rglob("*")) if p.is_dir() else [p]) if q.is_file()]
            if not found:
                missing_ev.append(str(s).replace("\\", "/"))   # requested evidence must exist
            ev += found
        groups[EVIDENCE_GROUP] = ev
    inv = {"git_head": _git(root, "rev-parse", "HEAD").stdout.strip(),
           "working_tree_clean": not _git(root, "status", "--porcelain").stdout.strip(),
           "files": {}, "missing": []}
    for grp, files in groups.items():
        for f in files:
            p = root / f
            if p.is_file():
                inv["files"][f] = {"group": grp, **file_hashes(p)}
            else:
                inv["missing"].append(f)
    covered = set(inv["files"])
    tracked = _git(root, "ls-files").stdout.split()
    inv["uncovered"] = [f for f in tracked if f.startswith(COVERED_DIRS) and f not in covered]
    if evidence:
        inv["missing"] += missing_ev
    return inv


def check_inventory(root: Path, inv: dict) -> list[str]:
    """Discrepancies between a manifest and the current files (empty list = intact)."""
    root, bad = Path(root), []
    for f, h in inv["files"].items():
        p = root / f
        if not p.is_file():
            bad.append(f"missing: {f}")
        elif _compare_key(file_hashes(p)) != _compare_key(h):
            bad.append(f"modified: {f}")
    return bad


# ----------------------------------------------------------------------------- git helpers
def git_blobs(root: Path, commit: str, paths: list[str]) -> dict:
    """Contents of `paths` at `commit` (None if absent), via one `git cat-file --batch` call."""
    inp = "".join(f"{commit}:{p}\n" for p in paths).encode()
    out = subprocess.run(["git", "cat-file", "--batch"], cwd=root, input=inp, capture_output=True, check=True).stdout
    res, i = {}, 0
    for p in paths:
        j = out.index(b"\n", i)
        head = out[i:j].split()
        if head[-1] == b"missing" or len(head) != 3:
            res[p] = None; i = j + 1; continue
        n = int(head[2]); res[p] = out[j + 1:j + 1 + n]; i = j + 1 + n + 1
    return res


def required_coverage(root: Path, commit: str) -> set:
    """Files a complete manifest must list, recomputed from the freeze commit's tree."""
    tracked = _git(root, "ls-tree", "-r", "--name-only", commit).stdout.split()
    fixed = {f for fs in FIXED_FILES.values() for f in fs}
    return {f for f in tracked if f.startswith(COVERED_DIRS)} | fixed


def _require_committed(root: Path, stage: str, paths: list[Path]) -> None:
    rel = [_rel(root, p) for p in paths]
    if _git(root, "ls-files", "--error-unmatch", *rel).returncode != 0 or _git(root, "status", "--porcelain", "--", *rel).stdout.strip():
        raise SplitAuthorizationError(f"{stage}: authorization record and manifest must be committed and unmodified")


# ----------------------------------------------------------------------------- authorization
def verify_authorization(stage: str, root: Path = REPO_ROOT) -> dict:
    root = Path(root)
    rec_path = root / FREEZE_DIR / f"{stage}_authorization.json"
    if not rec_path.is_file():
        raise SplitAuthorizationError(f"{stage}: no authorization record ({FREEZE_DIR}/{stage}_authorization.json)")
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SplitAuthorizationError(f"{stage}: unreadable authorization record: {e}") from None
    missing = [k for k in RECORD_FIELDS if not rec.get(k)]
    if missing or rec["stage"] != stage:
        raise SplitAuthorizationError(f"{stage}: invalid record (missing {missing}, stage {rec.get('stage')!r})")
    man_path = (root / rec["manifest_path"]).resolve()
    if not man_path.is_file() or (root / FREEZE_DIR).resolve() not in man_path.parents:
        raise SplitAuthorizationError(f"{stage}: manifest must exist under {FREEZE_DIR}/: {rec['manifest_path']}")
    if _compare_key(file_hashes(man_path)) != rec["manifest_sha256"]:   # LF-normalised: checkout-independent
        raise SplitAuthorizationError(f"{stage}: manifest SHA-256 does not match the authorization record")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("git_head") != rec["freeze_commit"] or not man.get("working_tree_clean") \
            or man.get("missing") or man.get("uncovered"):
        raise SplitAuthorizationError(f"{stage}: manifest is not a clean, complete inventory of the freeze commit")
    if _git(root, "cat-file", "-e", f"{rec['freeze_commit']}^{{commit}}").returncode != 0:
        raise SplitAuthorizationError(f"{stage}: freeze commit {rec['freeze_commit']} not found")
    if _git(root, "merge-base", "--is-ancestor", rec["freeze_commit"], "HEAD").returncode != 0:
        raise SplitAuthorizationError(f"{stage}: freeze commit is not an ancestor of HEAD")
    files = man.get("files") or {}
    if not files:
        raise SplitAuthorizationError(f"{stage}: manifest is empty")
    commit = rec["freeze_commit"]
    absent = sorted(required_coverage(root, commit) - set(files))
    if absent:
        raise SplitAuthorizationError(f"{stage}: manifest is incomplete (independent coverage check): {absent[:5]}")
    blobs = git_blobs(root, commit, sorted(files))
    wrong = [f for f, h in files.items() if blobs[f] is None or _compare_key(file_hashes(Path(f), blobs[f])) != _compare_key(h)]
    if wrong:
        raise SplitAuthorizationError(f"{stage}: recorded hashes do not match the freeze commit's blobs: {wrong[:5]}")
    bad = check_inventory(root, man)
    if bad:
        raise SplitAuthorizationError(f"{stage}: frozen files changed since freeze: {bad[:5]}")
    present = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "--", *[d.rstrip("/") for d in COVERED_DIRS]).stdout.split()
    added = sorted(set(present) - set(files))
    if added:
        raise SplitAuthorizationError(f"{stage}: unexpected files under frozen directories: {added[:5]}")
    _require_committed(root, stage, [rec_path, man_path])
    if stage == "freeze2":
        _check_freeze2_lineage(root, rec, man)
    return rec


def _load_stage(root: Path, stage: str) -> tuple[dict, dict]:
    rec = json.loads((root / FREEZE_DIR / f"{stage}_authorization.json").read_text(encoding="utf-8"))
    return rec, json.loads((root / rec["manifest_path"]).read_text(encoding="utf-8"))


def _check_freeze2_lineage(root: Path, rec2: dict, man2: dict) -> None:
    rec1, man1 = _load_stage(root, "freeze1")
    if rec2.get("freeze1_manifest_sha256") != rec1["manifest_sha256"]:
        raise SplitAuthorizationError("freeze2: record does not reference the accepted Freeze 1 manifest")
    if _git(root, "merge-base", "--is-ancestor", rec1["freeze_commit"], rec2["freeze_commit"]).returncode != 0:
        raise SplitAuthorizationError("freeze2: Freeze 1 commit is not an ancestor of the Freeze 2 commit")
    changed = [f for f, h in man1["files"].items() if h["group"] != EVIDENCE_GROUP and
               (f not in man2["files"] or _compare_key(man2["files"][f]) != _compare_key(h))]
    if changed:
        raise SplitAuthorizationError(f"freeze2: scientific inventory differs from Freeze 1: {changed[:5]}")


def require_frozen_config(split: str, cfg: dict, root: Path = REPO_ROOT) -> None:
    """For an authorized val/heldout run, the supplied configuration must equal the frozen one."""
    if split == "dev":
        return
    import tomllib
    rec = json.loads((Path(root) / FREEZE_DIR / "freeze1_authorization.json").read_text(encoding="utf-8"))
    blob = git_blobs(Path(root), rec["freeze_commit"], [f"configs/{split}.toml"])[f"configs/{split}.toml"]
    if blob is None:
        raise SplitAuthorizationError(f"no frozen configs/{split}.toml at the freeze commit")
    if tomllib.loads(blob.decode("utf-8")) != cfg:
        raise SplitAuthorizationError(f"supplied configuration differs from the frozen configs/{split}.toml")


def require_split_authorized(split: str, root: Path = REPO_ROOT) -> list[dict]:
    """Raise SplitAuthorizationError unless the split may be generated. dev is always permitted."""
    if split not in REQUIRED_STAGES:
        raise SplitAuthorizationError(f"unknown split {split!r}")
    return [verify_authorization(stage, root) for stage in REQUIRED_STAGES[split]]
