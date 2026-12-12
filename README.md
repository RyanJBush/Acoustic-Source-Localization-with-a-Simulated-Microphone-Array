# Acoustic Source Localization with a Simulated Microphone Array

[![CI](https://github.com/RyanJBush/Acoustic-Source-Localization-with-a-Simulated-Microphone-Array/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanJBush/Acoustic-Source-Localization-with-a-Simulated-Microphone-Array/actions/workflows/ci.yml)

Horizontal direction-of-arrival (DOA) estimation for one sound source, using a simulated 4-microphone array. Three established estimators are compared under simulated noise and reverberation in a pre-specified experiment whose protocol was privately frozen and timestamped in Git before validation and held-out evaluation. The scoring on 24 independent held-out rooms was done exactly once.

**Held-out result (negative):** frequency-domain SRP-PHAT was **not** meaningfully more accurate than plain cross-correlation.

| Primary endpoint (24 held-out room groups, 1,152 observations per method) | Value |
|---|---|
| MAE, A: cross-correlation + least squares | 4.119° |
| MAE, C: SRP-PHAT | 4.098° |
| Absolute improvement (C vs A) | 0.021° |
| 95 % paired room-group bootstrap CI | [−0.267°, +0.291°] |
| Relative improvement | 0.51 % |
| Pre-specified success (all four criteria) | **Not met** (1 of 4 met) |
| Estimator latency, p95 per call (CPU, single thread) | 1.09 ms (A), 1.08 ms (B), 1.92 ms (C) |
| Computational acceptance (p95 ≤ 25 ms, memory ≤ 1 GiB) | **Met** |

Phase weighting helped at high SNR in reverberant rooms: at 20 dB and RT60 0.5 s, SRP-PHAT's error was 0.94° lower than cross-correlation. It hurt at −5 dB: there, the error was 2.2° higher for SRP-PHAT and 2.6° higher for GCC-PHAT. Averaged over the pre-specified conditions, the two effects cancelled. As a secondary, descriptive finding (not a separately confirmed hypothesis test), GCC-PHAT with least squares had higher error than plain cross-correlation (−0.268°, 95 % CI [−0.518°, −0.038°]).

Methods used:
- generalized cross-correlation (Knapp & Carter, 1976);
- SRP-PHAT (DiBiase, 2000; DiBiase et al., 2001);
- the image-source room model (Allen & Berkley, 1979) via pyroomacoustics (Scheibler et al., 2018).

All four are established; nothing here is a new algorithm. The contribution is the controlled comparison: pre-specified thresholds, independent room groups, calibrated reverberation, one held-out run, independently re-verified statistics, and per-call latency records.

---

## 1. Research question
Do phase-weighted correlation (GCC-PHAT) and joint spatial scoring (SRP-PHAT) estimate the horizontal direction of a single source more accurately than ordinary cross-correlation, under simulated noise and reverberation, while keeping CPU processing latency low?

## 2. Engineering problem
Small devices (smart speakers, conferencing bars, robots) estimate where a talker is from a few closely spaced microphones. With an 8 cm array, the largest inter-microphone delay is about 5.3 samples at 16 kHz. Reflections and noise shift the correlation peak, and the estimate must fit a real-time budget. The question is whether the more expensive phase-weighted methods earn their cost.

## 3. Architecture
```
src/ssl_doa/
  geometry.py    array geometry, plane-wave TDOA model, circular error
  signals.py     sources, band energy, SNR scaling (in-band, exact)
  freefield.py   free-field propagation (fractional delays)
  room.py        pyroomacoustics shoebox ISM, RT60 calibration, T30 / DRR descriptors
  estimators.py  A: CC + LS, B: GCC-PHAT + LS, C: SRP-PHAT, D: exact-TDOA oracle
  scenarios.py   seeded room groups (dev / val / held-out) with split authorization
  evaluate.py    experiment loop, sequential, resource-gated
  stats.py       metrics, room-group endpoint, paired bootstrap
  bench.py       per-call latency benchmark
  resources.py   RAM / RSS / reflection-order gates
  freeze.py      freeze manifests and split authorization
scripts/         run monitor, benchmark, independent verifier, pilots
analysis/        final statistics recomputation, figures, local-reproduction helper
configs/         dev.toml, val.toml, heldout.toml, smoke.toml (frozen)
results/         every run's predictions, manifests, summaries, verification logs
provenance/      original Freeze 1 / Freeze 2 manifests and authorization records
```

![Array geometry](docs/figures/fig1_array_geometry.png)

## 4. Mathematical approach
Full derivations, sign conventions and edge cases are in [docs/MATH.md](docs/MATH.md).

**Time difference of arrival (TDOA), in seconds.** For microphones $m_i, m_j$ (positions in metres), a far-field unit direction $u$ and speed of sound $c$ (m/s):
$$\tau_{ij} = -\frac{(m_i - m_j)^\top u}{c}, \qquad |\tau_{ij}| \le \frac{\lVert m_i - m_j\rVert}{c}.$$

**Cross-correlation in the band** $K = \{k : 300 \le f_k \le 1400\ \text{Hz}\}$ (16,384-point FFT, $f_k$ in Hz, sampling rate $f_s$ = 16 kHz), evaluated at any real-valued lag $\ell$ **in samples**:
$$r_{ij}(\ell) = \sum_{k \in K} \operatorname{Re}\{X_i[k]\,X_j^*[k]\,e^{\,j 2\pi f_k \ell / f_s}\}, \qquad |\ell| \le \frac{f_s \lVert m_i - m_j\rVert}{c}.$$
The peak lag $\hat\ell_{ij}$ (samples) is converted to a TDOA estimate in seconds by $\hat\tau_{ij} = \hat\ell_{ij} / f_s$.

**GCC-PHAT** whitens the cross-spectrum so that only phase remains:
$$\Phi^{\text{PHAT}}_{ij}[k] = \frac{X_i[k]X_j^*[k]}{|X_i[k]X_j^*[k]| + \varepsilon}, \qquad \varepsilon = 10^{-6}\max_k |X_iX_j^*|.$$

**Least-squares direction (A, B, D).** The six pairwise TDOA estimates $\hat\tau$ (seconds) give
$$\hat u = -A^{+}(c\,\hat\tau), \quad A = [\,(m_i - m_j)^\top\,]_{\text{pairs}}, \qquad \hat\theta = \operatorname{atan2}(\hat u_y, \hat u_x).$$
Lags are searched only inside the physical bound; an infeasible peak is never clipped to the bound.

**SRP-PHAT (C)** scores every direction on a 1° grid jointly over all pairs, using the model TDOA $\tau_{ij}(\theta)$ in seconds (so $f_k \tau_{ij}$ is dimensionless), then applies a circular parabolic refinement:
$$P(\theta) = \sum_{(i,j)} \sum_{k \in K} \operatorname{Re}\{\Phi^{\text{PHAT}}_{ij}[k]\,e^{\,j 2\pi f_k \tau_{ij}(\theta)}\}, \qquad \hat\theta = \arg\max_\theta P(\theta).$$

**Circular angular error:** $e(\hat\theta, \theta) = \big|((\hat\theta - \theta + 180) \bmod 360) - 180\big| \in [0°, 180°]$. An invalid estimate is scored as 180°.

**Paired comparison.** The per-group endpoint $E_{m,g}$ is the mean error over the 8 noisy reverberant cells (2 RT60 × 4 SNR), with equal weight per cell. The contrast is $D_g = E_{A,g} - E_{C,g}$, with absolute improvement $\bar D$ and relative improvement $1 - \bar E_C / \bar E_A$. The 95 % CI is a percentile bootstrap: 10,000 room-group resamples, PCG64, seed 20261210.

## 5. Compared algorithms
| | Method | Delay or direction search |
|---|---|---|
| A | Ordinary cross-correlation + least squares | Band-limited correlation per pair, constrained peak, parabolic refinement |
| B | GCC-PHAT + the identical least-squares estimator | As A, on the PHAT-weighted cross-spectrum |
| C | Frequency-domain SRP-PHAT | Joint steered response over 360 directions, parabolic refinement |
| D | Exact spherical-TDOA oracle | True direct-path delays into the same least-squares solver (diagnostic only) |

All estimator settings were fixed before any validation or held-out data existed. Nothing was tuned.

## 6. Simulation design
- **Array:** 4 synchronized omnidirectional microphones on an 8 cm square; fs = 16 kHz; c = 343 m/s; 0.5 s observations.
- **Rooms:** shoebox image-source model (pyroomacoustics 0.10.1), 6–8 × 5–7 × 2.8–3.4 m, random array placement and rotation per room group.
- **Reverberation:** broadband RT60 targets of 0.25 s and 0.50 s, calibrated per room. Uniform absorption was solved iteratively until the Schroeder T30-derived RT60 was within 5 % (all 48 held-out conditions: −3.5 % to +3.8 %; reflection order ≤ 72). A free-field condition is included.
- **Noise:** independent white sensor noise scaled to an exact target **in-band** SNR of 20, 10, 0 and −5 dB (realized maximum deviation 1.4·10⁻¹⁴ dB). Noiseless copies serve as diagnostics.
- **Sources:** 3 flat-spectrum and 3 coloured noise sources per room, at 6 directions 60° apart with a random common offset, 1.5–2.5 m from the array.
- **Splits:** separate seed namespaces. Dev: 8 room groups. Validation: 12 groups (rehearsal). Held-out: 24 groups, locked behind two freeze authorizations.
- **Held-out size:** 2,160 observations (1,728 noisy, 432 noiseless) and 8,640 predictions, with 0 invalid estimates.

## 7. Evaluation methodology
- The primary endpoint, primary contrast (C vs A), success thresholds and bootstrap were fixed in [docs/PROTOCOL.md](docs/PROTOCOL.md) before validation. The protocol was frozen privately and timestamped in Git; it was **not** registered with an external public research registry. Where frozen files and scripts say "pre-registered", they mean this private Git freeze.
- **Freeze 1** locked the scientific source, configs and tests before the validation rehearsal. **Freeze 2** added the validation and benchmark evidence before the held-out split could be generated. Both use hashed manifests checked on every split access; the records are in [provenance/](provenance/).
- The held-out experiment ran once. Every number below was then recomputed two ways: by a verifier that does not import the package (300 / 300 checks), and by [analysis/final_statistics.py](analysis/final_statistics.py) (24 / 24 checks, exact agreement).

## 8. Final held-out results
| Metric (reverberant noisy conditions, 1,152 per method) | A: CC + LS | B: GCC-PHAT + LS | C: SRP-PHAT | D: oracle |
|---|---|---|---|---|
| MAE (°) | 4.119 | 4.387 | 4.098 | 0.004 |
| Median (°) | 2.84 | 2.67 | 2.50 | 0.004 |
| p90 / p95 (°) | 8.88 / 12.00 | 10.11 / 13.65 | 9.18 / 12.21 | 0.008 / 0.009 |
| Within 5° / 10° | 71.2 % / 92.4 % | 70.0 % / 89.8 % | 72.6 % / 91.2 % | 100 % / 100 % |
| Errors > 30° | 0.09 % | 0.69 % | 0.35 % | 0 % |
| Invalid estimates | 0 % | 0 % | 0 % | 0 % |
| Mean TDOA error (samples) | 0.889 | 0.846 | — | — |

| Paired contrast (24 groups) | Δ MAE (°) | 95 % CI (°) | Relative | Groups better / worse | SD of D_g (°) |
|---|---|---|---|---|---|
| **C vs A (primary)** | **+0.021** | **[−0.267, +0.291]** | **+0.51 %** | 13 / 11 | 0.716 |
| B vs A (secondary, descriptive) | −0.268 | [−0.518, −0.038] | −6.51 % | 10 / 14 | 0.621 |
| C vs B (secondary, descriptive) | +0.289 | [+0.111, +0.487] | +6.59 % | 16 / 8 | 0.482 |

Only C vs A is the pre-specified primary contrast. The B vs A and C vs B intervals are descriptive: they were not separately pre-specified hypothesis tests and are not corrected for multiplicity.

MAE (°) by condition:

| Condition | A | B | C |
|---|---|---|---|
| RT60 0.25 s, SNR 20 / 10 / 0 / −5 dB | 2.12 / 2.12 / 2.74 / 4.76 | 1.59 / 1.78 / 2.78 / 5.49 | 1.48 / 1.68 / 2.79 / 5.23 |
| RT60 0.50 s, SNR 20 / 10 / 0 / −5 dB | 3.86 / 3.96 / 5.15 / 8.24 | 3.34 / 3.52 / 5.75 / 10.86 | 2.92 / 3.05 / 5.24 / 10.39 |
| Free field, SNR 20 / 10 / 0 / −5 dB | 0.10 / 0.33 / 1.28 / 2.98 | 0.16 / 0.41 / 1.41 / 3.39 | 0.16 / 0.41 / 1.39 / 3.30 |
| Free field, noiseless | 0.015 | 0.019 | 0.008 |

![MAE by condition](docs/figures/fig2_mae_by_condition.png)
![Error versus SNR](docs/figures/fig3_error_vs_snr.png)
![Paired room-group differences](docs/figures/fig4_paired_group_difference.png)
![Error distribution](docs/figures/fig6_error_ecdf.png)

**Earlier splits, descriptive only.** These were not confirmatory, and nothing was tuned on them.

| Split | C vs A improvement | 95 % CI |
|---|---|---|
| Dev | 0.309° (6.9 %) | [−0.005°, 0.628°] |
| Validation rehearsal | 0.679° (15.8 %) | [0.287°, 1.047°] |

The held-out estimate was smaller than both. The spread across splits is consistent with the between-group SD of about 0.7°.

## 9. Computational benchmark
Frozen method:
- 96 dev observations, 20 warm-up calls and 20 timed repetitions per method;
- 1,920 calls per method, 5,760 raw records;
- method order rotated per call; single-threaded BLAS;
- Intel Core i7-14650HX, Windows 11, Python 3.12.

Each call runs the full estimator, from the 4-channel signal to the azimuth.

| Method | Median | p95 | Real-time factor (p95) |
|---|---|---|---|
| A: CC + LS | 0.817 ms | 1.086 ms | 0.0022 |
| B: GCC-PHAT + LS | 0.837 ms | 1.084 ms | 0.0022 |
| C: SRP-PHAT | 1.564 ms | 1.922 ms | 0.0038 |

- One-time initialization: 46.8 ms, including a 37.1 MiB SRP steering table.
- Peak process-tree memory: 211 MiB.
- Raw records: [results/bench/bench_m2a_raw.csv](results/bench/bench_m2a_raw.csv).
- These timings are hardware-specific.

![Latency](docs/figures/fig5_latency_ecdf.png)

## 10. Outcome
| | Status |
|---|---|
| Engineering completion | Complete: estimators, simulator, calibration, freeze mechanism, verification, benchmark |
| Computational acceptance | **Met**: every p95 ≤ 25 ms; peak memory 211 MiB ≤ 1 GiB |
| Experimental success | **Not met** |

Experimental success criteria (pre-specified), all four required:

| Criterion (C vs A) | Threshold | Held-out | Met? |
|---|---|---|---|
| Relative MAE reduction | ≥ 15 % | 0.51 % | No |
| Absolute MAE reduction | ≥ 1° | 0.021° | No |
| Lower bound of paired 95 % CI | > 0 | −0.267° | No |
| Clean free-field degradation | ≤ 1° | −0.007° (none) | Yes |

**Conclusion.** Under this design, SRP-PHAT's joint spatial scoring did not improve on plain cross-correlation. In a secondary, descriptive contrast, PHAT weighting on its own (method B) gave higher least-squares error than plain cross-correlation. The SNR breakdown suggests a mechanism, which this experiment did not test directly: whitening removes the reverberant spectral colouring that biases the correlation peak at high SNR, but at 0 to −5 dB it gives equal weight to noise-dominated bins.

## 11. Installation and reproduction
Requires Python 3.12 (64-bit) on Windows or Linux, CPU only. All dependencies install from pinned binary wheels.

**Windows (PowerShell)** — uses the Python launcher to select 3.12 explicitly:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements-lock.txt
python -m pip install --no-deps -e .
```
If script execution is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first, or use `.venv\Scripts\activate.bat` from `cmd`.

**Linux (bash)**:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-lock.txt
python -m pip install --no-deps -e .
```
The remaining commands are the same on both platforms once the environment is active.
| Task | Command |
|---|---|
| Tests | `python -m pytest -q` |
| Recompute held-out statistics from the published predictions | `python analysis/final_statistics.py` |
| Independent verification of the held-out artifacts | `python scripts/verify_dev_results.py --split heldout --indir results/heldout --out <new dir>` |
| Regenerate figures | `python analysis/make_figures.py` |
| Re-run the dev experiment (needs ≥ 2 GiB free RAM) | `python -m ssl_doa run --config configs/dev.toml --out <new dir>` |
| Re-simulate the locked val / held-out splits | see [docs/PROVENANCE.md](docs/PROVENANCE.md#re-simulating-the-locked-splits) |

Validation and held-out generation are refused by default in this repository. The original authorization records name private commits that are not in this public history. A documented helper creates clearly labelled **local-reproduction** records with the same audited mechanism. A re-simulation is not the original confirmatory run, whose outputs are in `results/heldout/`.

## 12. CLI demo
```bash
python -m ssl_doa demo --azimuth 60 --snr 10                     # free field
python -m ssl_doa demo --azimuth 200 --snr 0 --acoustic rt025    # reverberant room
python -m ssl_doa run --config configs/smoke.toml --out results/smoke_demo
```

## 13. Testing and CI
- 154 tests cover:
  - geometry and sign conventions, plane-wave and exact delays, the infeasible-peak regression;
  - the PHAT and SRP identities;
  - simulator validation against analytic direct-path and first-order image models;
  - SNR scaling, the statistics and bootstrap, resource gates;
  - the freeze and split-authorization mechanism, using synthetic git repositories.
- GitHub Actions is configured to run the tests on Windows and Ubuntu with Python 3.12, recompute the held-out statistics, run the independent verifier and regenerate the figures ([.github/workflows/ci.yml](.github/workflows/ci.yml)). This text does not claim a passing status: the badge at the top and the [Actions tab](https://github.com/RyanJBush/Acoustic-Source-Localization-with-a-Simulated-Microphone-Array/actions/workflows/ci.yml) show the actual result of the most recent hosted run.
- One test assertion was corrected for publication; the change is documented in [docs/PROVENANCE.md](docs/PROVENANCE.md).

## 14. Limitations
- **Simulated, not recorded.** Shoebox rooms with specular image sources and uniform absorption; no diffuse scattering, furniture, air absorption or real-world domain shift.
- **Idealized array and scene.** One stationary source; azimuth only, with no elevation estimate; ideal, synchronized, matched omnidirectional microphones.
- **Band and reverberation definitions.** Processing is restricted to 300–1,400 Hz. RT60 was calibrated broadband. The in-band T30-derived RT60 is lower (held-out: 0.215–0.242 s for the 0.25 s target, 0.388–0.426 s for 0.50 s). All RT60 values are T30-derived (−5 to −35 dB fit, extrapolated), not a directly measured 60 dB decay.
- **Statistical power.** 24 independent held-out room groups. The CI half-width is about 0.28°, so effects much smaller than about 0.3° cannot be resolved.
- **Hardware-specific latency.** Timings come from one laptop CPU, single-threaded, excluding audio I/O.
- **Real-world performance not shown.** No real recordings, moving sources or multiple talkers were evaluated.

## 15. Future work
- Evaluate on measured room impulse responses or recorded array data to test domain shift.
- Use SNR-aware or partial phase weighting (for example a β-PHAT exponent), fixed in a new frozen protocol before evaluation rather than tuned on held-out data.
- Add elevation and multi-source scenes, and larger or non-planar arrays.

## 16. References and license
- Knapp, C. H., & Carter, G. C. (1976). The generalized correlation method for estimation of time delay. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 24*(4), 320–327. https://doi.org/10.1109/TASSP.1976.1162830
- DiBiase, J. H. (2000). *A high-accuracy, low-latency technique for talker localization in reverberant environments using microphone arrays* [PhD thesis]. Brown University.
- DiBiase, J. H., Silverman, H. F., & Brandstein, M. S. (2001). Robust localization in reverberant rooms. In M. Brandstein & D. Ward (Eds.), *Microphone Arrays* (pp. 157–180). Springer. https://doi.org/10.1007/978-3-662-04619-7_8
- Allen, J. B., & Berkley, D. A. (1979). Image method for efficiently simulating small-room acoustics. *The Journal of the Acoustical Society of America, 65*(4), 943–950. https://doi.org/10.1121/1.382599
- Scheibler, R., Bezzam, E., & Dokmanić, I. (2018). Pyroomacoustics: A Python package for audio room simulation and array processing algorithms. *Proc. IEEE ICASSP 2018*, 351–355. https://doi.org/10.1109/ICASSP.2018.8461310
- Schroeder, M. R. (1965). New method of measuring reverberation time. *The Journal of the Acoustical Society of America, 37*(3), 409–412. https://doi.org/10.1121/1.1909343
- ISO 3382-2:2008. *Acoustics — Measurement of room acoustic parameters — Part 2: Reverberation time in ordinary rooms.*
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.

Code: MIT License ([LICENSE](LICENSE)). Third-party dependencies and their licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Development was AI-assisted, using Claude Code for implementation and ChatGPT for technical review and independent computational checks. Reported results are supported by automated tests, committed experimental artifacts and reproducible verification scripts.
