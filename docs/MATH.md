# Mathematical conventions and methods (draft, Milestone 1)

All localisation methods here are **established** (GCC: Knapp & Carter 1976; SRP-PHAT: DiBiase 2000,
DiBiase/Silverman/Brandstein 2001; image method: Allen & Berkley 1979; simulator: Scheibler et al. 2018,
pyroomacoustics). Nothing here is presented as novel. Citations are from memory and still need a
citation audit before publication.

## 1. Geometry and sign convention
- Array frame: metres; azimuth θ counter-clockwise from +x, wrapped to [0, 360).
- Microphones: M1 (−0.04, +0.04), M2 (+0.04, +0.04), M3 (+0.04, −0.04), M4 (−0.04, −0.04).
- Pairs (fixed order): (1,2), (1,3), (1,4), (2,3), (2,4), (3,4).
- Exact propagation (simulators): r_i = ‖s − m_i‖, t_i = r_i / c, τ_ij = t_i − t_j. Positive τ_ij means mic i receives later.
- Plane-wave model (estimators): τ_ij = −(m_i − m_j)ᵀ u / c, where u is the unit vector from the array centre to the source.
- Physical bound: |τ_ij| ≤ d_ij / c. This is 3.7318 samples for adjacent pairs and 5.2775 samples for diagonal pairs (fs = 16 kHz, c = 343 m/s).
- Circular error: e(a, b) = |((a − b + 180) mod 360) − 180| ∈ [0, 180].

## 2. Front end (identical for every deployable method)
- X_m = rfft(x_m, nfft = 16384). Since 16384 ≥ 2N − 1 for N = 8000, correlation is linear and there is no circular aliasing (tested).
- Band bins: K = {k : 300 ≤ f_k ≤ 1400 Hz}, which is 1,126 bins (k = 308…1433). All other bins are discarded.
- Cross-spectra: Φ_ij[k] = X_i[k] · conj(X_j[k]).
- Band-limited correlation at any real lag τ (in samples):

  r_ij(τ) = Σ_{k∈K} Re{ Φ_ij[k] · exp(+j 2π f_k τ / fs) }

  This peaks at τ = +τ_ij · fs, matching the sign convention. Up to the factor 2/nfft it equals the circular correlation of the independently band-passed channels (tested).
- PHAT weighting: Φ / (|Φ| + ε), with ε = 10⁻⁶ · max_k |Φ_ij[k]| per pair. Zero bins stay zero.

## 3. Constrained pairwise delay (methods A and B)
1. Evaluate r(τ) exactly at integer lags −K…K, where K = ⌈L⌉ + 2 and L = d·fs/c. The two guard samples exist only to support interpolation.
2. **Interior candidates:** integer local maxima refined by a 3-point parabola, kept only if the refined τ ∈ [−L, L].
3. **Boundary candidates:** τ = ±L.
4. Score every candidate **exactly** with r(τ) and return the arg-max. Exact ties go to the first candidate in ascending lag.

An infeasible peak is never clipped to the boundary. The boundary is returned only when r(±L) is itself the largest feasible value, and it is then flagged `tdoa_at_boundary`.

Regression test: `tests/test_estimators.py::test_infeasible_peak_is_not_reported_at_boundary`.

## 4. Least-squares direction (A, B, D)
- Solution: û = −A⁺ (c τ̂), where A has rows (m_i − m_j)ᵀ. For this square array AᵀA = 0.0256·I (condition number 1).
- Azimuth: atan2(û_y, û_x).
- ‖û‖ is recorded as a diagnostic only.
- Invalid if τ̂ is non-finite or ‖û‖ ≤ 10⁻⁹ (`undefined_direction`). This prevents atan2(0, 0) = 0° from becoming a valid prediction.
- Flag `weak_direction` if ‖û‖ < 0.2. This flag never invalidates the estimate.

## 5. SRP-PHAT (C)
- Objective: P(θ) = Σ_p Σ_{k∈K} Re{ Φ̃_p[k] · exp(+j 2π f_k τ_p(θ)) }, with τ_p(θ) from §1 and Φ̃ the PHAT-weighted cross-spectrum.
- Steering table: 6 × 360 × 1126 complex128 = 37.1 MiB, built once (≈ 45–50 ms measured).
- Peak refinement: 3-point parabola on the circular grid, with neighbours wrapping 359° ↔ 0°.
- Invalid cases:
  - `flat_objective`: span(P) ≤ 10⁻¹⁰ · Σ|Φ̃|.
  - `ambiguous_tie`: exact ties (within 10⁻¹² · Σ|Φ̃|) between separate maxima.
- A single contiguous tied plateau resolves to its centre, flagged `tie_plateau`.
- With unit-modulus spectra, P(θ) equals the independent beamformer-power identity (|Σ_m X̃_m e^{j2πf t_m(θ)}|² − M)/2 (tested).

## 6. Oracle (D)
Exact direct-path spherical TDOAs fed to the same LS estimator. This is an idealised diagnostic of geometric-model bias (≤ 0.0102° at 1.5 m), not a deployable competitor.

## 7. Simulation
**Free field:**
- y_i(t) = s(t − r_i/c) / (4π r_i).
- Exact delays come from an FFT phase ramp on a zero-padded buffer; the Nyquist bin uses its real projection.
- Validated against an independent Kaiser-windowed sinc FIR (relative in-band energy error < 10⁻⁶).

**Room (pyroomacoustics 0.10.1 ShoeBox ISM):**
- Deterministic settings: no ray tracing, no randomised ISM, no air absorption, HPF off, c = 343.
- Uniform energy absorption e.
- RIR sample n corresponds to physical time (n − 40)/fs. Direct-path amplitude is 1/r.
- Validated in-band against analytic direct-path and first-order image models (relative error < 2·10⁻³ and < 5·10⁻³), with group delay within 0.01 sample.

**Observation layout:**
- Source buffer: 3.0 s (48,000 samples), raised-cosine tapered over 256 samples at each end.
- Crop: [2.0 s, 2.5 s) in physical time. The 2.0 s pre-roll must be ≥ RIR length, which is enforced, so the crop is steady state with no onset cue.

## 8. SNR definition (approved)
- Sensor noise: broadband white, independent per microphone.
- Scaling: the gain g makes Σ_m E_band(clean_m) / Σ_m E_band(g·n_m) equal the target. This is exact because E_band is quadratic.
- In-band energy uses the estimator front end: E_band(x) = (1/nfft) Σ_{k∈K} w_k |X_k|², with w = 2, or 1 at DC/Nyquist. Parseval over all bins is tested.
- The clean signal includes direct and reflected paths.
- Recorded: realized in-band SNR (independently re-measured), full-band SNR, per-mic SNRs, and signal and noise powers.

## 9. RT60 (T30) and truncation
- Method: Schroeder backward integration from the direct path, least-squares fit between −5 and −35 dB, RT60 = −60/slope.
- A channel is **truncated** if the EDC reaches −35 dB *after* the first missing reflection (the shortest order-(N+1) image path / c). Truncated channels are never accepted.
- Room-level pass: every channel valid and untruncated, AND |median T30 / target − 1| ≤ 0.20.
- Order rule: start at pra.inverse_sabine's order. If any channel is truncated, multiply the order by 1.25, up to a resource cap.
- Absorption calibration (enabled in the configs): e₀ = Sabine value. Iterate a ← a · (T30_median / target) with a = −ln(1 − e), until |T30_median/target − 1| ≤ 0.05.
  - Each iteration recomputes all RIRs of the room and re-applies the truncation rule.
  - Acceptance is unchanged: ±20% and no truncation.

## 10. Implementation notes (Milestone 1 findings)

**Fractional-delay Nyquist bin.**
- nfft is even, so bin N/2 (Nyquist) is real-valued.
- A delay ramp e^{-jπd} at that bin makes it complex. Its real part is cos(πd).
- Simply zeroing the bin dropped real signal energy, and integer delays were then not exact (found by test).
- The fix sets X[N/2] ← Re{X[N/2]}·cos(πd). This is the real projection of the ideal delayed bin and keeps the output real.
- Integer delays are now exact. The simulator agrees with an independent Kaiser windowed-sinc FIR (`tests/test_freefield.py`).

**Pyroomacoustics attenuation is 1/r, not 1/(4πr).**
- In pyroomacoustics 0.10.1, the image-source amplitude is `att / dist` (`simulation/ism.py`).
- Measured: a direct-path RIR peak of 0.4275 at r = 2 m, about 1/r × sinc.
- The analytical free-field simulator uses 1/(4πr).
- The two simulators differ by a constant factor of 4π. That factor cancels in every DOA estimator (PHAT is scale-free; CC/LS and SRP peaks are scale-invariant) and in the in-band SNR, which is set relative to the clean signal.
- `tests/test_room.py` checks room-vs-analytical agreement after the ×4π factor.

**Ambiguous peaks.**
- CC/GCC: an integer peak that falls outside ±L is never clipped. Only feasible candidates are scored (§3).
- LS: an undefined direction (‖û‖ ≤ 1e-9) is invalid, not 0°.
- SRP: exact ties between *separate* maxima give `ambiguous_tie` and are invalid. A DC-only input produced four exactly tied maxima and was previously reported as a valid 45°.
- SRP: a single contiguous tied plateau resolves to its centre and is flagged `tie_plateau`.
- Invalid estimates get a 180° penalty and are counted. They are never dropped.

**Cold vs warm import latency (pyroomacoustics).**
- First import on this machine: 15.36 s (cold disk cache, `results/env_gate.json`).
- Later imports in fresh processes: 0.89–1.07 s (median 0.94 s, n = 38 pilot workers).
- Neither is part of estimator latency. The benchmark times only `Localizer.estimate` after warm-up, and reports `Localizer` initialisation (≈ 50 ms, mostly the 37.1 MiB SRP steering table) separately.
