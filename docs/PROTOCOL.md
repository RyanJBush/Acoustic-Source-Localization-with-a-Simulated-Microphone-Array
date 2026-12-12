# Experiment protocol — Freeze 1 candidate (Milestone 2B)

**Status:** Freeze 1 protocol (M2C).
- Validation requires a valid Freeze 1 authorization; held-out additionally requires a valid Freeze 2 authorization (§10).
- This document replaces the M1 provisional protocol and supersedes `docs/FREEZE1_PROTOCOL_DRAFT.md` (revision 2), which is kept as a pointer only.
- [D] = a decision made without explicit prior guidance; listed in `HANDOFF_M2A.md` §13.
- **Revision 2 (M2A)** decisions are retained: fixed M1 default configurations (no tuning); the 12 validation groups are a protocol rehearsal only; broadband RT60 labels with explicit nominal / realized-broadband / realized-in-band terminology; all original acceptance criteria preserved.
- **M2B corrections** (no change to methods, endpoints, thresholds or criteria):
  - calibration acceptance is now enforced in code (§5, §16);
  - the resource start requirement is checked before every high-order RIR computation (§6, §16);
  - split access uses auditable freeze authorizations instead of source edits (§10, §12);
  - the 1e-9° zero-baseline rule is applied consistently, including bootstrap resamples (§2, §17);
  - realized broadband and in-band acoustic descriptors are reported per room (§5);
  - the approved engineering checks are listed explicitly (§14).

## 1. Research question
- **Question:** in simulated single-source horizontal DOA estimation with a 4-mic, 8 cm square array, does SRP-PHAT (C) reduce the equal-weight mean penalised azimuth error relative to ordinary cross-correlation + least squares (A), under additive noise and reverberation, at real-time CPU cost?
- **Secondary, descriptive:** GCC-PHAT + LS (B) vs A (effect of phase weighting) and C vs B (effect of joint spatial scoring).
- A negative or null result is a valid outcome and will be reported as such.

## 2. Endpoints
**Primary endpoint, per room group g:**

  E_m(g) = (1/8) Σ_{a∈{RT60 0.25 s, 0.5 s}} Σ_{s∈{20,10,0,−5 dB}} mean_{6 directions} e_pen

- e_pen is the circular absolute azimuth error in [0°, 180°]; invalid estimates score 180°.
- MAE_m = (1/G) Σ_g E_m(g). Equal weight per condition and per group.

**Primary contrast:** C vs A, using:
- the paired difference D(g) = E_A(g) − E_C(g) (positive means C is better);
- the absolute reduction Δ = mean_g D(g);
- the relative reduction R = 1 − MAE_C / MAE_A.

**Zero-baseline rule [D]:** if MAE_A < 1e-9°, R is undefined. The relative criterion is then *not met*; only Δ is reported.
- The same 1e-9° threshold applies to every bootstrap resample: if any resample's baseline MAE is below it, the relative-reduction CI is reported as **undefined**, with the number of such resamples. Infinite or NaN interval endpoints are never reported. The absolute-difference bootstrap is unaffected.

**Secondary:**
- B vs A and C vs B (same statistics, descriptive, no success claim).
- Per-cell tables. Median, p90, p95, % ≤ 5°, % ≤ 10°, % > 30°, invalid rate.
- TDOA error (A, B), clean free-field and noiseless reverberant diagnostics.

## 3. Algorithms (fixed; no additions)
| Method | Definition (unchanged from M1, `src/ssl_doa/estimators.py`) |
|---|---|
| A — CC + LS | Band-limited (300–1400 Hz) cross-power, unweighted. Constrained per-pair delay search within the physical bound \|τ\| ≤ d/c, parabolic interpolation. Plane-wave LS û = −A⁺cτ. |
| B — GCC-PHAT + LS | As A, with PHAT weighting Φ/(\|Φ\| + ε), ε = ε_rel·max\|Φ\|, ε_rel = 1e-6 (shared with C). |
| C — SRP-PHAT | Frequency-domain SRP-PHAT, exact fractional steering on a 1° grid (default), circular 3-point parabolic refinement. Flat objective or separated tie → invalid. |
| D — oracle | Exact-TDOA LS. Diagnostic only, never a candidate. |

- **Configurations are fixed at these M1 defaults** (`Localizer()` defaults: nfft 16384, band 300–1400 Hz, ε_rel 1e-6, SRP grid 1°, parabolic refinement). No hyperparameter is tuned on any split.
- The CC baseline keeps the same band, front end, physical delay constraint and refinement as B. It is not weakened.
- PHAT-β, SCOT, ML and neural methods, and GPU are out of scope (future extensions only).

## 4. Simulator architecture and limits
**Free field:** analytical fractional-delay simulator, 1/(4πr) amplitude.
- The Nyquist-bin delay correction is documented in `docs/MATH.md`.

**Rooms:** pyroomacoustics 0.10.1 ShoeBox ISM, deterministic.
- Settings: no ray tracing, no randomized ISM, no air absorption, HPF disabled, c = 343 m/s.
- Direct path has 1/r amplitude (a constant scale, irrelevant after SNR normalisation). The 40-sample global delay is compensated.
- Frequency-independent uniform wall absorption.

**Known limits (publication limitations, §19):**
- Specular shoebox ISM only, with no diffuse scattering.
- Frequency-independent absorption.
- Single static far-ish source at equal height.
- No mic mismatch or sensor noise beyond additive noise.
- Realized in-band (300–1400 Hz) T30-derived RT60 is 15–23% shorter than the nominal target in the audited RT60 0.5 s rooms (`docs/ACOUSTICS_AUDIT_M2A.md`). This is a simulator characteristic and an experimental limitation; its precise cause has not been established.

## 5. Calibration (ratified)
Per room group and RT60 condition:
- **Configuration:** one physically valid uniform energy absorption e ∈ (0, 1).
- **Calibration target:** acoustic decay only. Never localization error.
- **Statistic:** broadband median Schroeder T30 (−5 to −35 dB fit) over all 6 sources × 4 mics, untruncated channels only.

**Update rule:**
- Start from the Sabine e.
- Update a ← a·T30_med/target, with a = −ln(1 − e). Up to 6 iterations; deterministic.

**Acceptance (enforced in code: `room.calibration_acceptance`; recorded per condition in the run manifest):**
- Any invalid channel, or any truncated channel at the order limit: **stop** (`CalibrationError` / `OrderGateError`).
- |T30_med/target − 1| ≤ 5%: **accept**.
- 5% < |T30_med/target − 1| ≤ 20%: **accept with an explicit calibration warning** (logged, and flagged in the manifest as `accepted_with_warning`).
- |T30_med/target − 1| > 20% (including after the maximum 6 iterations): **stop**.
- No silent geometry resampling; no condition is dropped. All 16 dev room conditions were within 5% (max |err| 2.7%).

**RT60 terminology (three distinct quantities; always named explicitly):**

| Term | Meaning | Role |
|---|---|---|
| Nominal RT60 target | The condition label: 0.25 s or 0.5 s | Defines the acoustic condition; not a measurement |
| Realized broadband T30-derived RT60 | Median Schroeder T30 of the full-band simulated RIRs (all source × mic channels) | Calibration statistic; convergence target 5%, outer acceptance limit 20% with warning (§16) (dev: max \|err\| 2.7%) |
| Realized in-band T30-derived RT60 | Same statistic after a zero-phase 300–1400 Hz band-pass | Reported descriptor only; never used for calibration or acceptance |

- The labels are targets for simulated broadband T30-derived RT60, not physical measurements.
- In the M2A audit (3 dev rooms), realized in-band values were +1.7% to −10.8% of the nominal target at 0.25 s and −15.1% to −22.7% at 0.5 s. This is documented as a simulator characteristic and limitation. Its precise cause is not established; candidate contributors (non-diffuse specular ISM decay, frequency-dependent interference of coherent images, filter and fit-range effects) are untested hypotheses.
- The absorption calibration and the processing band are **not** changed in response.
- **Acoustic descriptors per room (reporting only):** realized broadband T30-derived RT60, realized in-band T30-derived RT60 and in-band DRR, written to the run manifest (`inband_descriptors`) from the RIRs of that run; no additional simulation.
  - Definitions (identical to the M2A audit): Butterworth `butter(4, (300, 1400), 'bandpass', fs=16000, output='sos')` applied with `sosfiltfilt` after 0.2 s zero padding; Schroeder T30 fit −5 to −35 dB from the direct-path sample; DRR = energy within ±2.5 ms of sample `gd + round(t_dir·fs)` versus the rest of the band-passed RIR.
  - Undefined values (EDC never reaches −35 dB, non-negative slope, empty RIR) are reported as undefined with a reason, never imputed.
  - Descriptors never influence localization, calibration, configuration or success.
  - Dev: the dev RIRs were not retained; in-band values exist for the 6 audited room conditions only and the other 10 are reported as undefined (`results/m2b/acoustic_descriptors_dev.json`).

**Comparison:** the original Sabine-absorption results stay in `results/room_pilot/`.

## 6. Room-order rules
- **Start order:** 21 (RT60 0.25 s), 45 (RT60 0.5 s).
- **Escalation:** if any channel's −35 dB EDC crossing is later than the first omitted (order N+1) image arrival, the order rises ×1.25 (ceil), deterministically.
- **Hard cap: order 72** (resource policy). A configuration that needs more than 72 stops for review (§16).
- **Per-computation resource gate:** immediately before every RIR computation (including each calibration iteration and each escalation step), available RAM must be ≥ 1 GiB, and ≥ 2 GiB if the order exceeds 33. Otherwise the computation is refused (`ResourceGateError`). Sources are simulated sequentially.
- **Evidence the rule is adequate:** order convergence at fixed e and geometry (M2A audit). At the configured orders, omitted RIR energy is ≤ 6e-6 and broadband T30 change is ≤ 0.2% vs order 72.

## 7. Scenario generation
For each room group:
- **Room:** L ~ U[6, 8], W ~ U[5, 7], H ~ U[2.8, 3.4] m.
- **Array:** centre ≥ 1.0 m from the walls, height ~ U[1.2, 1.6] m, rotation ψ ~ U[0, 360).
- **Directions:** six array-frame azimuths, offset + 60°k, with offset ~ U[0, 60).
- **Sources:** distance ~ U[1.5, 2.5] m, at equal height, ≥ 0.5 m from the walls. Geometry is redrawn deterministically within the group stream until valid.
- **Geometry is shared** across the three acoustic conditions within a group.

## 8. Source distribution
- Gaussian noise sources band-limited to 200–3000 Hz: three flat and three coloured (−3 dB/octave).
- Randomly assigned to the six directions per group.
- 0.5 s observation, cropped in the steady state after a pre-roll longer than the RIR.

## 9. SNR methodology
- **Definition:** in-band (300–1400 Hz) SNR, averaged over mics, computed on the received reverberant signal vs the noise.
- **Levels:** 20, 10, 0 and −5 dB.
- **Noise:** spatially white Gaussian. One unit-noise draw per (group, direction, acoustic condition), scaled per SNR level.
- **Noiseless diagnostics:** free field, RT60 0.25 s and RT60 0.5 s, without noise.
- **Acceptance:** realized in-band SNR within 0.05 dB of target. M1 dev: max deviation 8.0e-15 dB [verified].

## 10. Splits and seeds
| Split | Code | Groups | Use |
|---|---|---|---|
| dev | 0 | 8 (0–7) | Development; already used (M1) |
| val | 1 | 12 | Protocol rehearsal only (§12); never used to revise anything |
| held-out | 2 | 24 | One confirmatory run after Freeze 2 |

- **Split access (`src/ssl_doa/freeze.py`):** dev is always accessible. val requires a valid Freeze 1 authorization; held-out requires valid Freeze 1 **and** Freeze 2 authorizations. The check runs in `make_group` before any random draw.
  - An authorization is `freeze/<stage>_authorization.json` (stage freeze1 / freeze2) naming the freeze commit, the committed manifest `freeze/<stage>_manifest.json`, its LF-normalised SHA-256 and the approval reference. Granting access adds files under `freeze/` only; frozen source and configuration are not edited.
  - Verified on every access: record complete and of the right stage; manifest SHA-256 matches; manifest was built on a clean tree at the freeze commit with no missing or uncovered files; coverage recomputed independently from the freeze commit's tree (empty or incomplete manifests rejected); every recorded hash equals the freeze commit's git blob; the freeze commit is an ancestor of HEAD; every manifest-listed file still has its frozen hash (text LF-normalised, binary raw bytes); no added files under `src/`, `configs/`, `scripts/`, `tests/`; record and manifest committed and unmodified; Freeze 2 names the Freeze 1 manifest digest (`freeze1_manifest_sha256`) and keeps its scientific inventory unchanged.
  - The configuration supplied to a val/held-out run must equal the frozen `configs/<split>.toml` at the freeze commit (and the root seed must match); an alternate TOML or a modified configuration dictionary is refused.
  - There is no configuration key or CLI option that bypasses the check.
- **Seeds:** root seed 20261210. Every stream comes from `SeedSequence(root, spawn_key=(split, namespace, *keys))`, with namespaces room / direction / source_type / source / noise / diagnostic.
- **Per group:** 6 directions × (3 acoustic × 4 SNR + 3 noiseless) = 90 observations. Held-out: 2,160 observations, 8,640 rows.
- **Power:** the 24-group held-out size is a bounded engineering design, not a power guarantee.
  - M1 dev SD of D(g) over 8 groups was 0.49° [verified]. With 24 groups the standard error of Δ is about 0.49/√24 ≈ 0.10° (estimate): a 1° effect would be well resolved; the 0.31° dev effect would sit near the CI boundary.

## 11. Estimator configuration (fixed; no candidates)
- All four methods use the fixed M1 default configuration of §3. There is **no configuration search** on any split.
- The previously proposed six-configuration SRP-PHAT search (grid × ε) is withdrawn and will not be run. No GCC-PHAT or CC search.
- Rationale (reviewer decision): numerical correctness and computational performance are already demonstrated; there is no demonstrated need for tuning, and fixing the configuration removes all selection multiplicity.
- Any future variant (other grids, ε, PHAT-β, SCOT, learned methods) is out of scope and may only appear as a clearly labelled future extension.

## 12. Validation split: protocol rehearsal (not parameter selection)
**Purpose:** run the complete frozen pipeline once on the 12 validation groups to confirm that it executes end to end before the held-out run. It is a dress rehearsal, not an experiment.

**Procedure (after Freeze 1 approval and tag only):**
1. Build the Freeze 1 manifest at the tagged commit and commit `freeze/freeze1_manifest.json` plus `freeze/freeze1_authorization.json` (approval reference). No source or configuration file is edited; the held-out lock stays.
2. Run `ssl_doa run` with `configs/val.toml` (12 groups, all conditions, fixed configuration) under the resource policy.
3. Run the full analysis and the independent verification script on the val outputs (`--split val`, new output directory).
4. Run the benchmark with raw per-call records.

**Rehearsal checks (pass/fail, engineering only):**
- expected counts: 1,080 observations (864 noisy, 216 noiseless), 4,320 rows, 576 primary rows per deployable method;
- 0 verification discrepancies; SNR within 0.05 dB; every room-condition accepted under §5 (converged within the 5% target, or within the 20% outer limit with a recorded warning; none beyond 20%), with 0 truncated channels and order ≤ 72;
- resource policy respected (start ≥ 2 GiB, no watchdog stop); computational limits of §14 met.

**Rules:**
- Validation results must **not** be used to revise estimator configurations, thresholds, the primary endpoint, contrasts, the held-out design or any analysis choice.
- Validation localization performance is reported descriptively in the rehearsal record and in the final report, labelled as validation.
- If the rehearsal reveals a software defect: stop, preserve all outputs, report the defect with evidence and request approval. Any fix is disclosed, re-verified on dev, and the rehearsal is re-run in full; the fix may not be chosen or tuned to change validation performance.
- Freeze 2 records the rehearsal outputs, their hashes and the unchanged configuration before the held-out run.

## 13. Experimental success thresholds (held-out; success requires ALL; unchanged)
1. R ≥ 15% relative reduction in primary MAE (C vs A), with the zero-baseline rule of §2.
2. Δ ≥ 1.0° absolute reduction.
3. Lower bound of the paired room-group percentile bootstrap 95% CI of Δ > 0.
4. Clean free-field degradation: mean noiseless free-field error of C minus A ≤ 1.0°.

Thresholds are not lowered. Dev-split values are descriptive only. M1 dev: R = 6.9%, Δ = 0.31°, CI [−0.005°, 0.628°], so criteria 1–3 were not met on dev.

## 14. Computational acceptance and engineering completion (separate from success; unchanged)
- **Computational acceptance** (both required):
  - p95 estimator processing latency ≤ 25 ms per 0.5 s observation, for each deployable method;
  - peak process-tree memory ≤ 1 GiB.
  - Real-time factor (latency / 500 ms) is reported descriptively only; it is not an additional criterion.
  - Platform: single-threaded BLAS, native Windows benchmark host. M1 dev: p95 1.04 / 1.09 / 1.92 ms (A / B / C).
- **Engineering completion:** all tests pass, the verification script reports 0 discrepancies, and all artifacts are hashed. This is independent of whether success criteria are met.
- **Approved engineering checks (retained; unchanged):**
  - noiseless analytical fractional-delay recovery within 0.02 samples on the defined fixtures (`tests/test_estimators.py`);
  - clean free-field MAE ≤ 0.5° per deployable method (unit fixture in `tests/test_estimators.py`; run-level check in `scripts/verify_dev_results.py`; dev: 0.011 / 0.016 / 0.009° for A / B / C);
  - realized in-band SNR within 0.05 dB of target (dev max deviation 8.0e-15 dB).
- Engineering completion, computational acceptance and experimental success are reported separately; none implies another.

## 15. Invalid handling
- Invalid estimates score 180° and are counted. Nothing is dropped or re-run.
- **Triggers:**
  - non-finite input, silence or wrong shape;
  - no in-band energy;
  - LS undefined direction;
  - SRP flat objective or separated tie.
- Negative and invalid results are preserved in every artifact.

## 16. Failure handling
| Event | Action |
|---|---|
| Calibration converges within 5% | accept |
| Within 20% but not 5% after 6 iterations | accept with explicit calibration warning, flagged in the manifest and reported per room [D] |
| Outside 20%, or any invalid channel, or any truncated channel at order 72 | stop the run (enforced in code). No silent geometry resampling, no dropped condition. Report and request review |
| Order > 72 needed | stop. Request authorization with configuration and expected resources |
| Resource gate: available < 2 GiB at start, or before any RIR computation above order 33 | do not start / refuse that computation; report. No repeated retries or bypass |
| Available < 1 GiB or tree RSS > 1 GiB during a run | watchdog terminates. Partial outputs kept, labelled incomplete; restart from scratch only |
| Verification discrepancy | stop. Preserve originals. Report the defect before any interpretation |
| Software defect found after Freeze 2 | report it. No silent re-run of held-out; any re-run needs approval and is disclosed |

## 17. Statistics
- **Unit of inference:** room group. Observations within a group are not independent.
- **Bootstrap:** paired percentile bootstrap over groups.
  - 10,000 resamples, seed 20261210, numpy PCG64 `integers(0, G, (10000, G))`.
  - CI = 2.5 / 97.5 percentiles (linear interpolation) of the mean D and of R.
  - R and its CI follow the 1e-9° zero-baseline rule of §2 (undefined, never infinite).
  - Independent verification reproduces this PCG64 bootstrap exactly (authoritative). A Mersenne-Twister bootstrap is reported as a descriptive sensitivity comparison only, not an acceptance gate.
- **Primary inference:** C vs A only, on the 24 held-out groups. B vs A and C vs B are secondary, descriptive and not multiplicity-adjusted.
- **Also reported:** all G paired group differences, between-group SD, and a t-approximation half-width (descriptive).

## 18. Benchmark methodology
- **Host and threading:** CPU only. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` all = 1.
- **Workload:** 96 dev observations, 20 warm-up calls per method, 20 repetitions.
  - Method order rotated per (rep + observation) to avoid order bias.
  - `perf_counter_ns` around the estimator call only. Initialisation (SRP table) reported separately.
- **Records:** raw per-call latencies are saved (`*_raw.csv`: method, rep, observation, order position, latency_ns). The M1 benchmark stored aggregates only.
- **Verification:** 1,920 records per method, unique (method, rep, observation) combinations, rotation pattern, aggregates recomputed from raw records, p95 ≤ 25 ms, and resource record (start ≥ 2 GiB, minimum available ≥ 1 GiB, peak tree RSS ≤ 1 GiB).
- **Watchdog:** runs during benchmarking (0.1 s memory polling).
- **Cold vs warm import:** cold import latency is reported separately and excluded from per-observation latency.

## 19. Reproducibility
- `requirements-lock.txt` (pinned, `--only-binary`), Python 3.12, `pip check` clean.
- Commit hash and SHA-256 manifest of every file in the Freeze 1 manifest (`docs/FREEZE1_MANIFEST_PROPOSED.md`); raw-byte hash for every file plus an LF-normalised hash for text files.
- **Configuration:** fixed defaults, no selection step.
- **Commands:**
  - `python -m pytest`
  - `python -m ssl_doa run --config <cfg> --out <dir>` (enforces the resource gate)
  - `python scripts/verify_dev_results.py --split {dev,val,heldout} --out <new dir>` (expected counts per split: 90G observations, 360G rows, 48G primary rows per method; refuses to write into an existing non-empty directory)
  - `python scripts/hash_inventory.py --out <manifest.json> [evidence...]` / `--check <manifest.json>` (nonzero exit on missing, uncovered or modified files)
  - `python scripts/bench.py --config configs/dev.toml --reps 20 --out ...`
- **Not claimed:** Ubuntu and hosted CI have NOT been executed.

## 20. Publication limitations
- Simulation only: specular shoebox, frequency-independent absorption, one array geometry, single static source, equal height, white noise.
- RT60 labels are nominal targets for simulated broadband T30-derived RT60. Realized in-band (300–1400 Hz) T30-derived RT60 is 15–23% shorter than nominal in the audited 0.5 s rooms; the cause is not established.
- A dev-split effect below thresholds was observed before freeze. Held-out results may be null.
- Publication is blocked until the privacy review (`docs/PUBLICATION_PRIVACY.md`) is approved.
