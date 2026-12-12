# Provenance of this public repository

## Where it came from
The experiment was developed in a private repository. That repository's full commit history, including the Freeze 1 and Freeze 2 commits and tags, is kept unchanged as the original evidence record. It is **not** part of this public history.

This repository was exported from one private commit with `git archive` and then published as a fresh history. Every published file falls into one of three classes:

| Class | Files | Relation to the private source |
|---|---|---|
| Unchanged | All source, configs, scripts, the frozen protocol and maths documents, results and figures, except the files listed below | Byte-identical under LF normalization |
| Sanitized | 7 run logs under `results/` (benchmark logs, pytest logs, validation launcher logs) | Absolute local paths replaced by `<repo>` and `<home>`; nothing else changed |
| Changed or added for publication | `README.md`, `tests/test_m2b.py` (one test, below), `LICENSE`, `THIRD_PARTY_NOTICES.md`, `docs/PROVENANCE.md`, `.github/workflows/ci.yml`, `analysis/local_reproduction_authorize.py`, `provenance/freeze_original/` (moved from `freeze/`) | Public-facing files and the documented correction |

Private working notes, such as milestone handoffs, review correspondence and the privacy procedure, are not published. A private mapping file links the source commit to this tree, with per-file SHA-256 values.

**Unpublished reference in the frozen protocol.** `docs/PROTOCOL.md` is a frozen file and mentions `HANDOFF_M2A.md`. That reference intentionally points to a private milestone handoff that is not published. It is left as written so that the frozen file stays byte-identical to its recorded hash; the link does not resolve in this repository.

**What "pre-registered" means here.** The protocol (`docs/PROTOCOL.md`) was frozen privately and timestamped in Git before the validation rehearsal and before held-out generation, and its hash was checked on every split access. It was not registered with an external public research registry. Frozen files and analysis scripts that use the word "pre-registered" refer to this private Git freeze.

## Freeze records
`provenance/freeze_original/` holds the original records, unmodified:

| Stage | Locked | Manifest SHA-256 (LF-normalized) | Files |
|---|---|---|---|
| Freeze 1 | Scientific source, configs, tests and method docs, before the validation rehearsal | `1fbadc434ba745ccde8530c8d7116e77ea36b44eaf830fad8f4991f167545cb9` | 86 (51 scientific + 35 evidence) |
| Freeze 2 | Freeze 1 content, plus validation and benchmark evidence, before held-out generation | `569553073b5af0a117c6ff553de0b17f800f2bbae3e544227c25c0b64d62b3ba` | 115 (51 scientific + 64 evidence) |

The records name private commit IDs. Those commits are not in this repository, so the records cannot be verified against git objects here. Their per-file hashes can still be compared with the published files. Every scientific file in both manifests is published unchanged, except `README.md` and `tests/test_m2b.py`, which changed for the reasons given on this page. Evidence files are published unchanged except the sanitized logs: 2 of Freeze 1's 35 evidence files and 5 of Freeze 2's 64 differ from their recorded hashes only by the path redactions.

The held-out split was generated once, after Freeze 2 verified 115 / 115 files against the working tree and the git blobs. Its outputs are in `results/heldout/` and its monitor and checks in `results/m3c/`. It was not re-run.

## Publication-only test correction
`tests/test_m2b.py::test_real_repository_val_and_heldout_locked` asserted that the real repository refuses both the validation and held-out splits. That was true when the test was frozen. It stopped being true after the authorized Freeze 1, when validation became accessible by design. In the frozen private repository, the test therefore fails: 153 passed, 1 failed (`results/m3c/pytest_m3c.txt`). It was intentionally left unchanged there, so that the frozen record would stay exact.

In this public copy, it is replaced by `test_real_repository_split_access_matches_freeze_records`, which checks the stage-appropriate rule:
- A split is accessible exactly when every stage it requires (`val`: Freeze 1; `held-out`: Freeze 1 and Freeze 2) has an authorization record that verifies.
- With any required record absent, access must be refused.
- This repository ships no `freeze/` records, so here the test asserts that validation and held-out are refused.

The synthetic authorization regression tests are unchanged. They build temporary git repositories and exercise valid, missing, tampered, uncommitted, non-ancestor and lineage-breaking records.

## Re-simulating the locked splits
```bash
git switch -c my-work            # start from a clean tree
python analysis/local_reproduction_authorize.py
python scripts/run_monitored.py --monitor-out out/monitor.json -- python -m ssl_doa run --config configs/heldout.toml --out out
```
The helper creates a local branch, `local-reproduction`. On it, it commits Freeze 1 and Freeze 2 records for the current commit through the same `ssl_doa.freeze` mechanism. Both records are labelled `LOCAL REPRODUCTION - not an independent approval`. Do not push that branch.

The simulation is seeded and deterministic, so a re-simulation on the same library versions should reproduce `results/heldout/observations.csv`. That has not been checked on other platforms. A re-simulation is a reproduction check, not a second confirmatory experiment. The run needs at least 2 GiB of free RAM, and reflection order is capped at 72.

## Citations
`docs/MATH.md` is a frozen document. Its note that the citations were "from memory" predates the citation audit. The checked references are in the README.

## Continuous integration
`.github/workflows/ci.yml` is configured to run on Windows and Ubuntu with Python 3.12. Configuration alone is not evidence that it passes: the result of each hosted run is recorded only in the repository's Actions tab.
