# Multi Position Room Equalization Project Record

This CSE 5403 project tested whether one six-filter parametric equalizer could improve measured room responses at unseen listening positions, and whether a smooth worst-seat objective or a custom generalized Gauss–Newton solver offered an advantage. Shared EQ substantially reduced error on every spatial holdout. Gauss–Newton reached stationarity in the fewest calls, but on the robust loss its endpoints were worse than those of L-BFGS-B and differential evolution. The robust objective reliably lowered the worst *training* seat, and that benefit did not transfer to held-out seats.

All numbers below come from the committed results, generated on an Apple M1 Pro (macOS, Python 3.13.x, the locked environment) by `scripts/reproduce.py`. The single source for every headline value is [results/KEY_RESULTS.md](results/KEY_RESULTS.md) ([JSON](results/key_results.json)).

## Original plan and completed work

The [project specification](PROJECT_SPEC.md) gives the original research plan, mathematical formulation, and acceptance criteria. The course proposal (*Robust Multi Seat Room Equalization*, October 17, 2026) set the scope. The table maps each planned item to its evidence.

| Planned work | Executed protocol | Evidence |
|---|---|---|
| Validate measured data and a basic EQ fit | Fit six peaking filters to nine positions and score twelve disjoint positions on the same plane. | [Smoke summary](results/smoke/summary.json), [response plot](results/smoke/responses.png) |
| Single seat vs mean vs smooth worst seat | No EQ, center single-seat, mean, and robust EQ with an alpha sweep {0, 0.25, 0.5, 0.75, 1} at τ = 2 dB², on identical splits. | [Main scores](results/main/scores.csv), [alpha sweep](results/main/tradeoff.png) |
| Held-out receiver generalization | Original: one 126-position strip, three nested draws of 3/10/20 positions. Extended: all four edge strips with ten draws each (120 splits), plus single-seat controls at a random and at the farthest training seat. | [Main manifest](results/main/manifest.json), [rotating holdout](results/spatial_cv/summary.csv) |
| Custom damped Gauss–Newton | Projected damped generalized Gauss–Newton with an analytic Jacobian, outer-loss curvature, projected Armijo search and a gradient fallback. | [solvers.py](src/room_eq/solvers.py), [objectives.py](src/room_eq/objectives.py) |
| Levenberg–Marquardt baseline | Bounded trust-region reflective least squares (`scipy.optimize.least_squares`, TRF), the bounded counterpart of LM, on the mean loss. SciPy's `lm` method has no bounds. | [Solver study](results/solvers/summary.csv) |
| BFGS baseline | L-BFGS-B, the bounded limited-memory BFGS method, on both losses. | [Matched benchmark](results/main/solver_summary.csv) |
| Multistart | 51 starts per local solver with best-of-k curves and endpoint counts. | [Multistart curves](results/solvers/best_of_k.csv), [figure](results/solvers/multistart.png) |
| Global search baseline | Differential evolution (five seeds, 60,000-call budget) with and without an L-BFGS-B polish. | [Solver study runs](results/solvers/runs.csv) |
| Peak-informed initialization | One peak start vs five matched random-center starts and a near-flat start, on ten splits (70 fits). | [Per-split summary](results/initialization/summary.csv) |
| Temperature continuation | Training-only pilot selects a schedule, then it is compared with direct fitting under a shared evaluation cap. | [Pilot ranking](results/ablation/schedule_ranking.csv), [runs](results/ablation/continuation_runs.csv) |
| Filter count study (2, 4, 6, 8) | 2, 4, 6, 8, 10 and 12 filters on 12 rotated splits, plus solver cost on the matched split. | [Filter count summary](results/filter_count/summary.csv) |
| Noise sensitivity | Gaussian dB noise (0.5–4 dB) and measured placement jitter (5 and 10 cm), refit and scored on clean data. | [Sensitivity summary](results/sensitivity/summary.csv) |
| Perceptual frequency weighting | Uniform, ERB-rate and linear-Hz weights, each used to fit and to score. | [Weighting summary](results/weighting/summary.csv) |
| 50 Hz–16 kHz band | 256 points with 1/6-octave power smoothing and 6 or 10 filters, plus a smoothing check at 50–500 Hz. | [Wideband summary](results/wideband/summary.csv) |
| Theoretical lower bounds | Unrestricted per-frequency correction: closed-form mean floor, smooth-objective floor, exact mean/max floor, and the worst-seat floor. | [bounds.py](src/room_eq/bounds.py), [spatial floors](results/spatial_cv/bounds.csv) |
| Audio demonstration | Synthesized dry clip rendered through measured responses at four seats with and without EQ, loudness matched. | [Audio manifest](results/audio/manifest.json) |
| Report and presentation | 11-page report and 12-slide deck with timed notes (written before the extended studies; see "Report updates" below). | [Report](report/room_equalization.pdf), [slides](presentation/room_equalization_slides.pdf) |

### Scope changes from the proposal

- **Dataset.** The proposal named the Aalto Arni dataset (five receivers per configuration). The project uses MeshRIR S1-M3969 instead. Its dense 5 cm grid supports spatial holdouts with a controlled gap and the measured placement-jitter study, which five receivers cannot. Arni remains a possible extension.
- **Band.** The core experiments use 50–500 Hz, where room modes dominate and spatial sampling at 5 cm is dense. The 50 Hz–16 kHz band is a separate study with 1/6-octave smoothing.
- **Solvers.** Levenberg–Marquardt and BFGS are represented by their bounded counterparts (TRF and L-BFGS-B), since every fit has box bounds. TRF applies to the mean loss only, because the log-sum-exp term has no least-squares form.
- **Not done.** No Arni data, no listening tests, no phase or decay-time criteria, and no real-time deployment. The proposal excluded the last two from the core scope.

## Data and analysis conventions

- **Dataset:** MeshRIR S1-M3969 release 1.2, 3,969 single-source measurements at 48 kHz.
  - The experiments use the middle horizontal plane (z = 0): 441 positions, x and y from −0.5 to 0.5 m.
  - The source is at (2.0, 1.5, 0.0) m.
  - The archive is `data/raw/S1-M3969_npy.zip` with MD5 `2cb598eb44bb9905560c545db7af3432`.
  - [Dataset release and attribution](https://zenodo.org/records/10852693)
- **Model:** six peaking biquads (RBJ cookbook) over 50–500 Hz.
  - 128 log-frequency samples with uniform weights.
  - Bounds: −12 to +6 dB gain per filter, Q from 0.3 to 10, centers inside the band.
  - Gain penalty λ = 0.01.
  - Primary robust setting: α = 0.5 and τ = 2 dB².
  - Settings live in [smoke.yaml](configs/smoke.yaml), [main.yaml](configs/main.yaml), [ablation.yaml](configs/ablation.yaml) and [extended.yaml](configs/extended.yaml).
- **Level reference:**
  - The matched benchmark uses the grand mean of its nine training positions.
  - Every spatial study uses the center receiver (ID 1984), which lies in every training region. That receiver also supplies the anchor single-seat baseline.
- **Metrics:**
  - Pooled RMSE weights squared error across seats and frequencies before the square root.
  - Worst-seat RMSE is the largest individual seat RMSE.
  - Each fit is selected by its training objective, never by held-out data.
- **Lower bounds:**
  - Replacing the cascade with an arbitrary shared dB correction and dropping the nonnegative gain penalty can only lower each objective.
  - So the unrestricted minima bound every parametric fit on the same seats.
  - The exact mean/max floor is bracketed by smooth minima at τ decreasing to 10⁻⁴. The certified lower and attained values agree within 2×10⁻⁴ dB² on the matched split.
- **Rotating holdout:**
  - Each strip ("+x", "−x", "+y", "−y") is the 126 positions at least 0.25 m from the center line on that side.
  - Training positions come from the opposite half, including the center line.
  - "+x" with seeds 101, 202 and 303 is the original protocol and reproduces it to within 1.5×10⁻⁴ dB.

## Results

### Original studies

| Finding | Measured result |
|---|---|
| Smoke test | Held-out pooled RMSE fell from 6.85 to 4.62 dB, and worst-seat RMSE from 8.13 to 6.03 dB (TRF, 624 calls). |
| Matched solver benchmark | All 20 fits reached the shared tolerance. Median calls, Gauss–Newton vs L-BFGS-B: 116 vs 443 (mean loss) and 126 vs 374 (robust loss). L-BFGS-B reached the lowest objective for both losses (10.125 and 10.915 dB²). |
| Spatial holdout, 20 training positions | Median pooled / worst-seat RMSE: no EQ 7.73 / 9.02 dB, center single-seat 4.93 / 6.17, mean 5.10 / 6.32, robust 5.13 / 6.36 dB. |
| Robust vs mean (9 pairs) | Robust EQ reduced worst-seat RMSE in 7 of 9 training and 2 of 9 holdout comparisons. Paired medians: −0.036 dB (training) and +0.064 dB (holdout). |
| Temperature continuation | The pilot selected 32 → 8 → 2 dB². Continuation lowered the final objective on 2 of 5 starts and used more calls on all five (93–130 extra). Median calls: 233 vs 126 for direct fitting. Best: 11.243 vs 10.995 dB². All ten endpoints were stationary. |
| Peak-informed starts | Against the median random-center start on each spatial split, peak placement improved the initial objective on 9 of 9 splits and the final objective on 4 of 9. Median paired final difference +0.467 dB², median 16 extra calls. All 70 fits were stationary. |

### Extended solver study (matched split, 51 starts per local solver)

| Loss | Solver | Stationary | Best | Median | Within 1% of best | Distinct endpoints | Median calls | Median calls to final |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | Gauss–Newton | 51/51 | 10.125 | 10.643 | 16% | 28 | 114 | 80 |
| Mean | L-BFGS-B | 51/51 | 10.125 | 10.474 | 8% | 24 | 381 | 259 |
| Mean | TRF least squares | 40/51 | 10.125 | 10.422 | 8% | 14 | 321 | 236 |
| Mean | Differential evolution | 0/5 | 10.320 | 10.353 | 0% | 5 | 47,790 | — |
| Mean | DE + L-BFGS-B polish | 5/5 | 10.125 | 10.226 | 60% | 3 | 48,150 | — |
| Robust | Gauss–Newton | 51/51 | 10.995 | 11.191 | 0% | 21 | 122 | 90 |
| Robust | L-BFGS-B | 51/51 | 10.842 | 11.426 | 14% | 26 | 373 | 273 |
| Robust | Differential evolution | 0/5 | 11.055 | 11.141 | 0% | 5 | 51,840 | — |
| Robust | DE + L-BFGS-B polish | 5/5 | 10.842 | 10.915 | 80% | 3 | 52,182 | — |

Objectives are in dB². "Within 1%" counts runs whose final objective is within 1% of the best value any method found. "Distinct endpoints" counts final objectives distinct at 10⁻³. "Calls to final" counts calls until a run first came within 10⁻⁶ (relative) of its own final value.

- **Mean loss:** all methods, including the global search, share the best value 10.125, so it is very likely the global minimum.
  - The objective is strongly multimodal: 14–28 distinct stationary values per local solver.
- **Robust loss:** L-BFGS-B and polished DE share 10.842.
  - Gauss–Newton never found that basin in 51 starts; its best was 10.995.
  - Gauss–Newton is about three times cheaper per run, but its runs land in a narrower, worse set of basins.
  - Multistart crossover: below roughly 1,500–2,000 total calls, Gauss–Newton multistart gives the lower expected best objective (11.02 vs 11.15 dB² at 1,000 calls). Above that, L-BFGS-B overtakes it (10.92 vs 11.00 dB² at 3,000 calls), because Gauss–Newton plateaus near 11.0 dB² ([best-of-k curves](results/solvers/best_of_k.csv)).
- **TRF least squares:** its interior iterates approach active bounds slowly. In 11 of 51 runs a gain parameter was still converging to its +6 dB bound at the 2,500-call cap.
- **Differential evolution:** without a polish it stops short of stationarity. Its value is as a globalization check, not for efficiency.
- **Lower bounds (matched training seats):**
  - The mean-loss floor is 6.529 dB², a pooled RMSE floor of 3.614 dB, against a best mean fit of 4.289 dB.
  - The smooth robust floor is 7.027 dB² against a best of 10.842 dB².
  - The exact mean/max floor is 7.707 dB².
  - The worst-seat floor of 4.062 dB is the smallest worst-seat RMSE any shared correction can reach on these nine seats. The best robust fit reaches 5.068 dB.

### Rotating holdout (4 strips × 10 draws × 3 training counts = 120 splits)

Median held-out RMSE over all 120 splits:

| Method | Pooled RMSE | Worst-seat RMSE | Median combined boost |
| --- | ---: | ---: | ---: |
| No EQ | 7.15 dB | 8.65 dB | — |
| Mean EQ | 4.96 dB | 6.14 dB | 8.9 dB |
| Robust EQ (α = 0.5) | 4.99 dB | 6.15 dB | 9.2 dB |
| Single-seat, center seat | 4.84 dB | 6.09 dB | 10.3 dB |
| Single-seat, random training seat | 5.19 dB | 6.54 dB | 10.3 dB |
| Single-seat, farthest training seat | 5.30 dB | 6.58 dB | 10.7 dB |

Paired differences against mean EQ. Wins count splits where the other method is lower. Intervals are 95% cluster-bootstrap intervals over (strip, seed). P-values come from two-sided sign tests.

| Comparison | Training worst-seat wins | Held-out worst-seat wins | Held-out worst-seat median | Held-out pooled wins | Held-out pooled median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robust − mean | 112/120 | 53/120 | +0.005 dB (−0.012, +0.017), p = 0.24 | 36/120 | +0.028 dB (+0.010, +0.042) |
| Single (center) − mean | 6/120 | 99/120 | −0.105 dB (−0.152, −0.070) | 103/120 | −0.127 dB |
| Single (random) − mean | 12/120 | 14/120 | +0.326 dB (+0.220, +0.414) | 14/120 | +0.214 dB |
| Single (farthest) − mean | 21/120 | 4/120 | +0.383 dB (+0.301, +0.480) | 1/120 | +0.375 dB |

- **Shared EQ transfers on every strip.** Median held-out pooled RMSE dropped by 1.7–2.7 dB from no EQ on all four strips.
- **The robust objective does what it optimizes, but only on training seats.** Its benefit there grows with training count (median −0.055, −0.076 and −0.100 dB for 3, 10 and 20 seats). On held-out seats it is indistinguishable from mean EQ, and it costs about 0.03 dB of pooled error.
  - The alpha sweep shows a monotone tradeoff in training. Median training worst-seat RMSE went from 5.01 dB (α = 1) to 4.92 dB (α = 0), while held-out worst-seat RMSE stayed between 6.15 and 6.16 dB.
- **The original single-seat result was a location effect.** The center seat is the training position closest to every test strip (25 cm), while the farthest training seat sat a median 0.75 m away.
  - A single-seat fit wins only at that nearest seat.
  - At a random or distant seat it loses to mean EQ in 106–119 of 120 splits.
  - Fitting several seats is much better than fitting a typical single seat. Proximity to the listening area matters as much as seat count.
- **Training-seat floors.** The unrestricted pooled RMSE floor rises from 2.87 dB (3 seats) to 3.45 dB (20 seats). The worst-seat floor rises from 2.96 to 3.93 dB. A spatially spread seat set cannot be equalized as tightly by one shared correction.

### Filter count (12 rotated splits of 20 training seats)

| Filters | Mean EQ held-out pooled | Held-out worst-seat | Training pooled | Median boost | Median calls |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5.62 dB | 6.88 dB | 5.23 dB | 5.2 dB | 33 |
| 4 | 5.11 dB | 6.33 dB | 4.49 dB | 8.2 dB | 144 |
| 6 | 4.93 dB | 6.09 dB | 4.37 dB | 8.8 dB | 412 |
| 8 | 4.88 dB | 6.00 dB | 4.28 dB | 8.7 dB | 565 |
| 10 | 4.83 dB | 5.98 dB | 4.22 dB | 8.7 dB | 796 |
| 12 | 4.84 dB | 6.06 dB | 4.08 dB | 9.7 dB | 905 |

No EQ: 7.15 dB.

- Training error keeps falling with more filters, but held-out error flattens after six to ten filters and rises slightly at twelve, which is the onset of overfitting.
- Headroom demand and cost grow with the filter count.
- On the matched split, median calls for the mean loss grew from 62 (2 filters) to 233–288 (10–12 filters) for Gauss–Newton and from 56 to 579–620 for L-BFGS-B.

### Sensitivity (12 rotated splits of 20 seats, five draws per level)

| Perturbation | Median EQ-curve change (RMS) | Median held-out pooled change | Median held-out worst-seat change |
| --- | ---: | ---: | ---: |
| Noise σ = 0.5 dB | 0.22–0.26 dB | ≤ 0.002 dB | ≤ 0.005 dB |
| Noise σ = 1 dB | 0.27–0.38 dB | ≤ 0.001 dB | ≤ 0.010 dB |
| Noise σ = 2 dB | 0.30–0.31 dB | ≤ 0.004 dB | ≤ 0.011 dB |
| Noise σ = 4 dB | 0.50 dB | ≤ 0.003 dB | ≤ 0.011 dB |
| Placement 5 cm | 0.44–0.51 dB | ≤ 0.006 dB | ≤ 0.016 dB |
| Placement 10 cm | 0.40–0.57 dB | ≤ 0.009 dB | ≤ 0.022 dB |

Ranges cover the mean and robust objectives.

- An 18-parameter EQ fitted to 20 seats × 128 frequencies averages out independent noise, so held-out error is essentially unchanged.
- The EQ-curve changes do not grow steadily with the noise level. Their size is set mostly by which nearby local minimum the multistart fit lands in, not by the noise amplitude.
- Measured placement error moves the EQ more than 4 dB of independent noise does, because it is spatially correlated. It still changes held-out error by hundredths of a decibel.

### Frequency weighting (12 rotated splits of 20 seats)

Median held-out pooled RMSE for mean EQ, by fit weighting (rows) and score weighting (columns):

| Fit \ Score | Uniform | ERB-rate | Linear Hz |
| --- | ---: | ---: | ---: |
| Uniform | **4.93** | 5.05 | 5.11 |
| ERB-rate | 4.96 | 5.07 | 5.11 |
| Linear Hz | 5.03 | 5.09 | 5.15 |

- ERB weights put about four times more weight at 500 Hz than at 50 Hz on this grid. Fitting with them did not improve the ERB-scored holdout: 4 of 12 paired wins, +0.013 dB median.
- Linear-Hz weighting, which reproduces raw FFT-bin density, was worse under every scoring rule: 1 of 12 wins for mean EQ.
- The uniform log-frequency weighting used throughout is therefore a sound default for this band. The proposal's perceptual weighting did not add value here.

### Wideband and smoothing (12 rotated splits per training count)

| Condition | Training seats | No EQ | Single (center) | Mean EQ | Robust EQ | Mean EQ boost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 Hz–16 kHz, 6 filters | 20 | 4.56 | 3.21 | 3.07 | 3.03 | 5.7 dB |
| 50 Hz–16 kHz, 10 filters | 20 | 4.56 | 2.32 | 2.42 | 2.43 | 9.3 dB |
| 50 Hz–16 kHz, 10 filters | 3 | 4.56 | 2.32 | 2.46 | 2.37 | 9.6 dB |
| 50–500 Hz, raw fit | 20 | 7.15 | 4.84 | 4.93 | 4.99 | 8.8 dB |
| 50–500 Hz, smoothed fit, raw score | 20 | 7.15 | 4.83 | 5.00 | 5.02 | 9.3 dB |

Values are median held-out pooled RMSE in dB, on 1/6-octave smoothed spectra for the wideband rows.

- Over the full band, a shared EQ removes most of the broadband tilt and the high-frequency roll-off, roughly halving the error.
- The 60–120 Hz modal dip at the source position remains after EQ. Filling it would need more than the +6 dB per-filter boost.
- Smoothing the fitting data at 50–500 Hz slightly hurt raw-scored error, so the core studies' unsmoothed fit stands.

### Audio demonstration

- **Fit:** the mean EQ from the "+x" strip, seed 101, 20 training seats.
- **Seats rendered (RMSE without EQ → with EQ):**
  - center training seat 1984: 6.64 → 4.01 dB
  - worst training seat 2191: 8.89 → 5.91 dB
  - median held-out seat 2037: 7.87 → 5.10 dB
  - worst held-out seat 2080: 9.02 → 6.32 dB
- **Files:** WAVs are 16-bit, 48 kHz, 6.5 s, with peaks at most 0.89. Each EQ clip has the same RMS as its uncorrected clip.
- **Use:** a presentation aid, not evidence of listening preference.

## Result audit and interpretation

- **Tests:** 42 tests pass with the dataset installed. Five of them need the archive and skip without it. The suite covers:
  - filter responses against SciPy SOS
  - analytic gradients and Jacobians (uniform and weighted) against finite differences
  - PSD curvature
  - the residual form of the mean objective
  - every solver on a bounded quadratic, including Gauss–Newton's failed-line-search and stationary-start paths
  - known cases for every lower bound
  - rotated splits
  - smoothing, jitter, weighting and bootstrap helpers
  - absence of leakage in every published split
  - recomputation of published held-out scores from saved filter parameters (agreement within 10⁻⁹ dB)
- **Earlier audit:** the original audit recomputed saved objectives and metrics with SciPy SOS frequency responses and found agreement within 10⁻⁷.
  - The 126 original holdout positions are disjoint from the spatial training sets.
  - Four overlap the separate matched benchmark (IDs 1788 and 2164 in its training split, 1779 and 1780 in its test split). Rescoring without them left the primary robust result at 2 of 9 wins.
  - Rescoring on 1,024 frequencies kept 2 of 9 wins (+0.070 dB median).
- **Reproducibility:**
  - On one machine, every table regenerates bit for bit except wall-clock times. This was checked by running the pipeline twice on the M1 Pro.
  - The original Windows run agrees on every RMSE and every matched objective. It differs in iteration counts: L-BFGS-B medians 399 / 353, Gauss–Newton robust 129, continuation calls, and peak-initialization calls.
  - It also differs in one continuation endpoint: start `seed_59` reached 12.500 instead of 12.167 dB², so the continuation comparison read 1 of 5 there and 2 of 5 here.
- **Combined boost:**
  - The largest combined boost among the main fits was +12.10 dB, even with the +6 dB per-filter bound.
  - Single-seat fits need the most headroom (median 10.3 dB on the rotating holdout).
  - Combined boost is a diagnostic, not a constraint.
- **Dependence:** neighboring positions are correlated, training draws are nested, and each strip's test positions are reused across its draws.
  - The cluster bootstrap resamples (strip, seed) units to respect the nesting.
  - Sign-test and Wilcoxon p-values treat pairs as independent, so they are descriptive.

## Report and slide updates needed

The report and slides predate the extended studies and were built from the Windows run. To match the committed results:

1. **Matched solver numbers** (abstract, Section 6 table, slide 7):
   - L-BFGS-B median calls 399 → 443 (mean) and 353 → 374 (robust)
   - Gauss–Newton robust 129 → 126
   - median milliseconds 11 / 49 / 23 / 61 (mean Gauss–Newton, mean L-BFGS-B, robust Gauss–Newton, robust L-BFGS-B)
2. **Continuation** (abstract, Section 8 table and text, slide 10):
   - near-flat continuation calls 496 → 241
   - seed 23 direct calls 129 → 126
   - seed 59 continuation 12.500 → 12.167 dB² with 266 calls (ΔF +0.170 → −0.163)
   - median direct calls 126
   - "improved once" → "improved on two of five starts"
   - extra calls 96–351 → 93–130
   - median continuation projected norm 7.4×10⁻⁵
   - pilot median evaluations 200.5 / 250.5 / 312
3. **Peak initialization** (Section 9 table and text, slide 11):
   - median random-center calls 107 → 110, near-flat 132 → 130
   - median paired final difference +0.639 → +0.467 dB²
   - fewer calls in 2 of 9 comparisons (tied 1)
   - median 16 extra calls instead of 18
4. **Interpretation of the single-seat baseline** (Sections 7 and 10, slide 8): replace "competitive on this block" with the location result from the rotating holdout.
5. **New material:**
   - the extended solver study (TRF, DE, multistart, lower bounds)
   - the rotating holdout with confidence intervals
   - filter count, sensitivity, weighting, wideband and audio
   - the scope changes listed above
   - a contribution statement and team names, which the course requires and which are absent from the current title pages

## Limitations

- **One measurement setting:** one room, one source, one 1 m × 1 m horizontal plane, and magnitude response only. Generalization across rooms, sources and larger listening areas is unmeasured.
- **Flat target:** the target is flat with a common level reference, so level differences between seats remain in the error.
- **No listening tests:** there are no phase, decay-time or listening criteria. The audio is illustrative.
- **Robust objective scope:** it was tested at α ∈ {0, …, 1} with one temperature (τ = 2 dB²), plus the continuation schedules in the ablation.
- **Bounds and penalty:** the per-filter bounds and gain penalty are fixed. Headroom is monitored, not constrained.

## Reproduce and navigate

Use Python 3.13, uv, and curl. Start at the project root. The data command downloads about 996 MB on a fresh machine and verifies the published checksum. The reproduction command takes about ten minutes on an M1 Pro and rewrites every table, trace, figure, audio file and the key-results digest under `results/`.

```bash
uv sync --locked --python 3.13
.venv/bin/room-eq-data
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python scripts/reproduce.py
```

On Windows, use `.\.venv\Scripts\` in place of `.venv/bin/`.

For the code:

- **Start here:** [biquad.py](src/room_eq/biquad.py) (response and Jacobian), [objectives.py](src/room_eq/objectives.py) (objective, weights, residual form and curvature), and [solvers.py](src/room_eq/solvers.py) (all solvers).
- **Theory and shared pieces:** [bounds.py](src/room_eq/bounds.py) holds the lower bounds. [common.py](src/room_eq/common.py) holds the shared loading, fitting and scoring helpers.
- **Original studies:** [experiments.py](src/room_eq/experiments.py), [ablation.py](src/room_eq/ablation.py) and [peak_ablation.py](src/room_eq/peak_ablation.py).
- **Extended studies:** [solver_study.py](src/room_eq/solver_study.py), [spatial_cv.py](src/room_eq/spatial_cv.py), [filter_count.py](src/room_eq/filter_count.py), [sensitivity.py](src/room_eq/sensitivity.py), [weighting.py](src/room_eq/weighting.py), [wideband.py](src/room_eq/wideband.py) and [audio_demo.py](src/room_eq/audio_demo.py).
- **Digest:** [digest.py](src/room_eq/digest.py) writes [results/KEY_RESULTS.md](results/KEY_RESULTS.md).
