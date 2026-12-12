"""Freeze-manifest inventory (build) and integrity check.  Implementation: src/ssl_doa/freeze.py.

Build:  python scripts/hash_inventory.py --out <manifest.json> [evidence paths ...]
Check:  python scripts/hash_inventory.py --check <manifest.json>
Exit status is nonzero if the working tree is not clean, any manifest file is missing, any tracked file under src/, configs/,
scripts/ or tests/ is not covered, or (with --check) any file differs from the manifest.
Text files are compared by LF-normalised SHA-256, binary files by raw-byte SHA-256; both are recorded.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssl_doa.freeze import build_inventory, check_inventory  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--check")
    ap.add_argument("evidence", nargs="*", help="referenced evidence (files or directories)")
    a = ap.parse_args()
    if a.check:
        inv = json.loads(Path(a.check).read_text(encoding="utf-8"))
        bad = check_inventory(ROOT, inv) + [f"listed missing: {f}" for f in inv.get("missing", [])] \
            + [f"uncovered: {f}" for f in inv.get("uncovered", [])]
        print(f"checked {len(inv['files'])} files: {len(bad)} discrepancies")
        for b in bad:
            print("  ", b)
        return 1 if bad else 0
    inv = build_inventory(ROOT, a.evidence)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:   # LF on every platform
        f.write(json.dumps(inv, indent=1) + "\n")
    n_bin = sum(h["hash_mode"] == "binary_raw" for h in inv["files"].values())
    print(f"{len(inv['files'])} files hashed ({n_bin} binary raw, {len(inv['files']) - n_bin} text LF-normalised), "
          f"{len(inv['missing'])} missing, {len(inv['uncovered'])} uncovered, HEAD {inv['git_head'][:7]}, "
          f"clean={inv['working_tree_clean']}")
    for f in inv["missing"]:
        print("  missing:", f)
    for f in inv["uncovered"]:
        print("  uncovered:", f)
    if not inv["working_tree_clean"]:
        print("  working tree NOT clean: not valid as a freeze manifest")
    return 1 if inv["missing"] or inv["uncovered"] or not inv["working_tree_clean"] else 0


if __name__ == "__main__":
    sys.exit(main())
