# Room-acoustics audit (Milestone 2A, development split only)

**Scripts and outputs:**
- Scripts: `scripts/acoustics_audit.py` and `scripts/acoustics_audit_summary.py`.
- Raw per-order, per-mic results: `results/m2a/acoustics/g{0,2,7}_{rt025,rt050}.json`.
- Summary: `summary.json`. Figure: `edc_representative.png`. Band check: `band_trend.txt`. Monitoring: `monitor_log.json`.

**Subset:**
- Dev groups 0, 2 and 7. Groups 2 and 7 escalated to order 72 at RT60 0.5 s; group 7 had the tightest margin in M1.
- Both RT60 conditions.
- One source per room: the source with the smallest truncation margin in the dev pilot.
- 4 mics per source.
- Calibrated absorption and geometry are taken unchanged from `results/dev/manifest.json`.

**Labels:** "RT60 0.25 s / 0.5 s" are targets for the **simulated broadband Schroeder-T30-derived RT60** (median over source × mic channels). They are not physical measurements.

## 1. In-band filtering procedure

- **Primary method:** zero-phase Butterworth band-pass, 300–1400 Hz (`scipy.signal.butter(4, …, output="sos")` + `sosfiltfilt`, giving an 8th-order magnitude response with no phase delay).
- **Boundary effects:**
  - The RIR is zero-padded by 0.2 s before filtering, so the filter ring-down is integrated rather than cut off.
  - `sosfiltfilt` uses its default odd-extension padding at the start. The EDC starts at the direct-path sample, which is unchanged from the broadband method.
  - The filter's own impulse-response T30 is **0.010 s** [M], about 25–50× shorter than the room T30s, so filter decay does not bias the fit.
- **Sensitivity variant:** a brick-wall rfft mask, the same band as the estimator front end, with linear zero padding.
  - Its sinc ringing lengthens the tail. It gives in-band T30 2–29% longer than Butterworth, and the value drifts with RIR length; for example, group 2 RT60 0.25 s goes 0.280 → 0.291 s as the order rises 27 → 72.
  - It is reported, not used for conclusions.

## 2. Broadband vs in-band T30-derived RT60 (configured dev order, median of 4 mics) [M]

| Room | Order | Broadband T30 | In-band T30 (Butterworth) | In-band T20 | In-band EDT | min r² broadband / in-band | In-band DRR |
|---|---|---|---|---|---|---|---|
| g0 RT60 0.25 | 21 | 0.255 (+2.1%) | 0.254 (+1.7%) | 0.220 | 0.155 | 0.996 / 0.986 | −0.1 dB |
| g2 RT60 0.25 | 27 | 0.248 (−0.6%) | 0.226 (−9.7%) | 0.194 | 0.157 | 0.997 / 0.972 | −1.1 dB |
| g7 RT60 0.25 | 27 | 0.250 (0.0%) | 0.223 (−10.8%) | 0.222 | 0.184 | 0.999 / 0.990 | −3.8 dB |
| g0 RT60 0.5 | 57 | 0.494 (−1.2%) | 0.425 (−15.1%) | 0.401 | 0.320 | 1.000 / 0.992 | −5.0 dB |
| g2 RT60 0.5 | 72 | 0.487 (−2.6%) | 0.402 (−19.6%) | 0.391 | 0.358 | 1.000 / 0.993 | −5.4 dB |
| g7 RT60 0.5 | 72 | 0.493 (−1.4%) | 0.387 (−22.7%) | 0.373 | 0.326 | 1.000 / 0.995 | −8.4 dB |

**Findings:**
- **In-band decay is shorter than the broadband label.**
  - RT60 0.5 s rooms: −15% to −23% in-band. One room (g7, −22.7%) would sit outside the ±20% band *if* the label were defined in-band.
  - RT60 0.25 s rooms: +2% to −11%.
- **Fits are good** (in-band r² ≥ 0.972), but the decays are mildly non-exponential: EDT < T20 < T30, meaning the late decay is slower than the early decay. That is typical of a specular, non-diffuse shoebox ISM.
- **Frequency trend:** at RT60 0.25 s (g0, two sources), band T30 varies **non-monotonically** across 150–6000 Hz (0.209–0.267 s), with no systematic frequency trend. This fits narrowband estimation variance and coherent interference between images under frequency-independent absorption.
- The same check at RT60 0.5 s (order 72) was **refused by the resource gate** (1.76 GiB available, below 2 GiB), so the 0.5 s band trend is unmeasured.
- **The calibration was NOT changed** because of these differences.
  - Interpretation proposed for approval: the labels stay broadband simulated-T30 targets.
  - The in-band T30 / DRR are reported as secondary descriptors of the acoustic difficulty that the estimators actually see.

## 3. Distinguishability of the two reverberation conditions [M]

- **In-band T30 ratio (0.5 s condition / 0.25 s condition), same room:** 1.67 (g0), 1.78 (g2), 1.74 (g7).
- **In-band DRR difference:** 4.3–4.9 dB lower in the 0.5 s condition. This is a different source from the 0.25 s condition (min-margin choice), so it is indicative only.
- **Localization difficulty** (dev pilot, all 8 groups, noiseless): CC MAE 2.00° vs 3.89°, SRP 1.33° vs 3.08°.
- Conclusion: the conditions are clearly distinguishable in-band.

## 4. Truncation detector inspection

**Implementation** (`room.first_missing_arrival_s` → `min_image_distance`):
- It enumerates image positions per axis, x = 2mL + (1 − 2p)·xs, with reflection count |2m − p|.
- It takes the shortest path among images of **exactly** order N + 1.
- This matches the standard Allen–Berkley image lattice.

**Check: could a higher order arrive earlier?**
- For every audited channel (6 rooms × 4 mics × all orders), the earliest arrival among orders N+1 … N+40 was compared with order N+1 alone.
- The order N+1 image was the earliest in **24/24 channels at the configured order** (no earlier higher-order arrival found).

**Limitation, as the review notes:** EDC(t) = ∫ₜ^∞ h². Energy from omitted reflections lowers EDC at *every* t, so "t₋₃₅ < t_miss" alone does not prove the fit is unaffected. Section 5 quantifies the effect directly.

## 5. Order convergence (geometry and calibrated absorption fixed; single source; orders ≤ 72) [M]

Values are the maximum over the 4 mics of the relative change from the configured order to order 72.

| Room | Config → top | Δ energy broadband | Δ energy in-band | Δ T30 broadband | Δ T30 in-band | Δ in-band DRR |
|---|---|---|---|---|---|---|
| g0 RT60 0.25 | 21 → 72 | 5.9e-6 | 1.2e-6 | 1.95e-3 | 5.4e-4 | 1.0e-5 dB |
| g2 RT60 0.25 | 27 → 72 | 9.1e-8 | 9.6e-9 | 4.3e-5 | 2.3e-6 | 7.5e-8 dB |
| g7 RT60 0.25 | 27 → 72 | 1.1e-6 | 2.7e-8 | 4.5e-4 | 4.0e-6 | 1.6e-7 dB |
| g0 RT60 0.5 | 57 → 72 | 8.9e-8 | 1.5e-8 | 2.5e-5 | 2.3e-7 | 8.4e-8 dB |
| g2 RT60 0.5 | 45 → 72 (config = 72) | 1.4e-6 | 6.0e-8 | 4.8e-4 | 1.4e-5 | 3.3e-7 dB |
| g7 RT60 0.5 | 45 → 72 (config = 72) | 1.7e-5 | 4.1e-7 | 4.6e-3 | 2.0e-4 | 2.0e-6 dB |

**Conclusions:**
- At the configured orders, omitted energy is at most 6 ppm broadband and broadband T30 shifts at most 0.2%, so the order rule is adequate in these rooms.
- For rooms already at order 72, even order 45 is within 0.46% of order 72. With increments shrinking roughly geometrically, **no diagnostic above order 72 is needed**, so no authorization is requested.

## 6. Resource evidence (this audit)

- All 6 audit workers started at ≥ 2.14 GiB available.
- Peak worker process-tree RSS: 251 MiB. Minimum available RAM: 1.90 GiB. No kill.
- One extra diagnostic (RT60 0.5 s band trend) was refused at start by the 2 GiB gate (1.76 GiB available).

## 7. No simulator defect found

- Broadband T30 matches pra's own `measure_rt60` (M1).
- Results converge in order.
- The truncation detector behaves as designed.
- The in-band/broadband differences are reported for interpretation; they are not evidence of a defect.
