# Proposed Freeze 1 manifest inventory (Milestone 2B candidate — NOT applied)

**Status:** proposal for review. No freeze tag has been applied. Validation and held-out remain locked (no authorization record exists).

**Mechanism (`src/ssl_doa/freeze.py`, CLI `scripts/hash_inventory.py`):**
- Hashes every file below. Every file gets a raw-byte SHA-256; text files additionally get an LF-normalised SHA-256 (so CRLF and LF checkouts agree). Integrity comparison uses the LF hash for text and the raw hash for binaries.
- Records `git rev-parse HEAD` and whether the tree is clean.
- **Completeness:** lists any tracked file under `src/`, `configs/`, `scripts/` or `tests/` that is not in the manifest. Missing or uncovered files give a nonzero exit; `--check` also exits nonzero on any modified file.
- **Candidate inventory** (not a freeze): `results/m2b/freeze1_manifest_candidate.json`.

**Configuration decision (reviewer, M2A):** fixed M1 default estimator configurations, with no tuning and no selection script. Validation is a protocol rehearsal only.

## 1. Files and their role
| Group | File | Role |
|---|---|---|
| Simulation | `src/ssl_doa/freefield.py` | Analytical free-field fractional-delay simulator, observation layout, taper |
| | `src/ssl_doa/room.py` | pyroomacoustics ISM settings, RIRs, T30/EDC, truncation detector, calibration and its acceptance policy, order escalation, order cap, in-band descriptors |
| | `src/ssl_doa/signals.py` | Source signals, band energy, noise, in-band SNR scaling |
| | `src/ssl_doa/geometry.py` | Array geometry, rotation, exact TDOA, circular error, LS direction |
| Scenarios | `src/ssl_doa/scenarios.py` | Room/array/source sampling, seeds (`SeedSequence` spawn keys); calls the split-authorization check |
| Freeze and split access | `src/ssl_doa/freeze.py` | Manifest hashing, integrity check, Freeze 1 / Freeze 2 authorization verification |
| Estimators | `src/ssl_doa/estimators.py` | Front end, CC, GCC-PHAT, SRP-PHAT, oracle; fixed defaults |
| Evaluation and metrics | `src/ssl_doa/evaluate.py` | Observation loop, rows, 180° penalty, invalid handling, per-room acceptance and descriptors in the manifest |
| | `src/ssl_doa/stats.py` | Metrics, equal-weight endpoint, paired contrasts, bootstrap, 1e-9° zero-baseline rule |
| Benchmark | `src/ssl_doa/bench.py`, `scripts/bench.py` | Latency and RTF measurement, raw per-call records |
| Resource policy | `src/ssl_doa/resources.py`, `scripts/run_monitored.py` | 2 GiB start (also before each RIR above order 33), 1 GiB floor and RSS, order ≤ 72, watchdog |
| Entry points | `src/ssl_doa/cli.py`, `src/ssl_doa/__main__.py`, `src/ssl_doa/__init__.py` | `ssl_doa run` / demo; gates |
| Configuration | `configs/dev.toml`, `configs/smoke.toml`, `configs/val.toml` (12 groups), `configs/heldout.toml` (24 groups) | Split, groups, conditions, SNRs, band, order rules, cap 72; identical scenario rules |
| Analysis and verification | `scripts/verify_dev_results.py` (`--split dev/val/heldout`), `scripts/hash_inventory.py`, `scripts/dev_acoustic_descriptors.py` | Independent verification; manifest hashing; dev descriptor report |
| Acoustic diagnostics | `scripts/room_order_pilot.py`, `scripts/pilot_summary.py`, `scripts/acoustics_audit.py`, `scripts/acoustics_audit_summary.py`, `scripts/env_gate.py` | Order and calibration evidence, in-band audit, environment gate |
| Tests | `tests/*.py` (12 files, 143 tests at M2B) | Correctness fixtures and policy regression tests |
| Environment | `requirements.in`, `requirements-lock.txt`, `pip-freeze.txt`, `pyproject.toml`, `.gitattributes`, `.gitignore` | Pinned dependencies, Python 3.12, line endings |
| Protocol and method | `docs/PROTOCOL.md`, `docs/FREEZE1_MANIFEST_PROPOSED.md`, `docs/MATH.md`, `docs/ACOUSTICS_AUDIT_M2A.md`, `README.md` | Frozen definitions and reproduction commands |

Not in the manifest: `freeze/` (authorization records and committed manifests; outside coverage by design), `results/`, `dist/`, handoff documents.

## 2. Referenced evidence (hash recorded, not regenerated)
- `results/dev/{observations.csv, manifest.json, summary.json, sim_timing.json, monitor.json}`
- `results/m2a/verify/verify_output.json`, `results/m2a/acoustics/summary.json`, `results/m2b/acoustic_descriptors_dev.json`
- `results/bench/bench_dev.json`, `results/bench/bench_rt025.json`, plus `bench_m2a.json` and `bench_m2a_raw.csv` once collected

## 3. Steps at Freeze 1 (only after approval)
1. On a clean tree, run `pytest` and `scripts/verify_dev_results.py --split dev --out <new dir>`.
2. Run `scripts/hash_inventory.py --out freeze/freeze1_manifest.json <evidence...>`. It must exit 0 (0 missing, 0 uncovered, clean tree).
3. Write `freeze/freeze1_authorization.json` with `stage`, `freeze_commit` (= manifest `git_head`), `manifest_path`, `manifest_sha256` (LF-normalised `sha256_lf`, checkout-independent), `approved_by`, `approval_reference`, `approved_on`.
4. Commit only those two files under `freeze/` and apply an annotated tag (e.g. `freeze1`) to the frozen commit.
5. Validation (rehearsal) is then accessible; `require_split_authorized("val")` re-verifies the record, the manifest and every frozen file on each access. Held-out stays locked until Freeze 2.

**Freeze 2** adds `freeze/freeze2_manifest.json` and `freeze/freeze2_authorization.json` (the record must include `freeze1_manifest_sha256`; the scientific inventory must equal Freeze 1's), built after the rehearsal and recording:
- the validation rehearsal outputs and hashes (as referenced evidence);
- the unchanged configuration;
- the held-out command and expected counts (2,160 observations, 8,640 rows).
