# Robust Multi-Position Parametric Room Equalization

This project designs one parametric equalizer for multiple listening positions.
It uses measured room impulse responses to fit the equalizer and tests how
well the same correction works at positions that were held out of the fit.

## How it works

1. Convert measured MeshRIR impulse responses to decibel magnitudes at 128
   logarithmically spaced frequencies between 50 and 500 Hz. Use a common level
   reference from the training data.
2. Fit a cascade of six peaking biquads with bounded gain, center frequency,
   and Q. The mean objective averages errors across seats. The robust
   objective mixes the average with a smooth approximation of the worst-seat error.
3. Compare a custom projected, damped generalized Gauss–Newton solver with
   SciPy L-BFGS-B, bounded trust-region least squares (TRF), and differential
   evolution using the same starts, bounds and stopping test. Evaluate no EQ,
   single-seat EQ, mean EQ, and robust EQ on spatially separated holdouts.
4. Compare every fit with lower bounds from an unrestricted per-frequency
   correction, and test filter count, measurement noise and placement error,
   frequency weighting, a 50 Hz–16 kHz band, and rendered audio.

The spatial experiments use one source and one horizontal plane. Each keeps
126 test positions at least 25 cm from the training positions and repeats
the comparison with 3, 10, and 20 training positions.
[Model and derivation](report/room_equalization.pdf) · [Split IDs and settings](results/main/manifest.json) · [All headline numbers](results/KEY_RESULTS.md)

## Results

### Held-out room response

With 20 training positions, mean EQ reduced median pooled RMSE from **7.73
to 5.10 dB** on the original held-out strip.

| Method | Pooled RMSE | Worst-seat RMSE |
| --- | ---: | ---: |
| No EQ | 7.73 dB | 9.02 dB |
| Single-seat EQ (center seat) | 4.93 dB | 6.17 dB |
| Mean EQ | 5.10 dB | 6.32 dB |
| Robust EQ (α = 0.5) | 5.13 dB | 6.36 dB |

Values are medians across three training selections. Pooled RMSE combines
errors across seats and frequencies. Worst-seat RMSE is the largest individual
seat RMSE. [Full spatial scores](results/main/scores.csv)

![Held-out pooled and worst-seat RMSE for 3, 10, and 20 training positions](results/main/spatial_holdout.png)

Across all nine paired spatial comparisons, robust EQ improved worst-seat
RMSE over mean EQ in **7 of 9 training comparisons** and **2 of 9 holdout
comparisons**. The median change was −0.036 dB in training and +0.064 dB on
the holdout. [Paired results](results/ablation/paired_spatial.csv) · [Spatial error map](results/main/spatial_map.png) · [Mean versus worst-seat tradeoff](results/main/tradeoff.png)

### Rotating holdout (120 splits)

The rotating holdout repeats the spatial design with each of the four edge
strips of the plane as the test block. It uses ten nested training draws per
strip, for 120 splits in all. The original strip with seeds 101, 202 and 303
reproduces the main experiment.

| Method | Median pooled RMSE | Median worst-seat RMSE |
| --- | ---: | ---: |
| No EQ | 7.15 dB | 8.65 dB |
| Mean EQ | 4.96 dB | 6.14 dB |
| Robust EQ (α = 0.5) | 4.99 dB | 6.15 dB |
| Single-seat EQ, center seat | 4.84 dB | 6.09 dB |
| Single-seat EQ, random training seat | 5.19 dB | 6.54 dB |
| Single-seat EQ, training seat farthest from the test strip | 5.30 dB | 6.58 dB |

Paired against mean EQ on the same split (negative favors the other method):

| Comparison | Held-out worst-seat wins | Median change (95% cluster bootstrap) | Held-out pooled wins |
| --- | ---: | ---: | ---: |
| Robust − mean | 53 / 120 | +0.005 dB (−0.012, +0.017) | 36 / 120 |
| Single (center) − mean | 99 / 120 | −0.105 dB (−0.152, −0.070) | 103 / 120 |
| Single (random seat) − mean | 14 / 120 | +0.326 dB (+0.220, +0.414) | 14 / 120 |
| Single (farthest seat) − mean | 4 / 120 | +0.383 dB (+0.301, +0.480) | 1 / 120 |

- **Robust EQ:** it lowered the *training* worst seat in 112 of 120 splits but
  did not transfer to held-out worst seats. It cost a small, consistent
  pooled error (+0.028 dB median, interval excluding zero).
- **Single-seat baseline:** its strong showing comes from location. The
  center seat is the training position nearest every test strip. A
  single-seat fit at a random or a distant training position loses to mean
  EQ in about nine of ten splits.

[Rotating holdout scores](results/spatial_cv/scores.csv) · [Paired summary with sign and Wilcoxon tests](results/spatial_cv/summary.csv) · [Paired figure](results/spatial_cv/paired_worst_seat.png) · [By test strip](results/spatial_cv/holdout_by_orientation.png)

### Solver comparison

All 20 matched fits reached the shared projected-gradient tolerance.
Gauss–Newton used fewer joint objective and gradient calls at the median.
Its calls also computed curvature. L-BFGS-B reached the lowest observed
objective for both losses. [Solver summary](results/main/solver_summary.csv)

| Loss | Median calls, Gauss–Newton | Median calls, L-BFGS-B |
| --- | ---: | ---: |
| Mean | 116 | 443 |
| Robust | 126 | 374 |

![Convergence traces for Gauss–Newton and L-BFGS-B on mean and robust objectives](results/main/convergence.png)

The extended solver study uses the same nine seats and 51 starts per local
solver: the near-flat start and 50 seeded perturbations, the first four of
which are the matched starts. It adds bounded TRF least squares for the mean
loss and five differential evolution (DE) runs with and without an L-BFGS-B
polish. "Calls to final" is the number of calls before a run first came
within 10⁻⁶ of its own final objective, which removes differences in
stopping rules.

| Loss | Solver | Stationary | Best | Median | Runs within 1% of best | Median calls | Median calls to final |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | Gauss–Newton | 51/51 | 10.125 | 10.643 | 16% | 114 | 80 |
| Mean | L-BFGS-B | 51/51 | 10.125 | 10.474 | 8% | 381 | 259 |
| Mean | TRF least squares | 40/51 | 10.125 | 10.422 | 8% | 321 | 236 |
| Mean | DE + polish | 5/5 | 10.125 | 10.226 | 60% | 48,150 | — |
| Robust | Gauss–Newton | 51/51 | 10.995 | 11.191 | 0% | 122 | 90 |
| Robust | L-BFGS-B | 51/51 | 10.842 | 11.426 | 14% | 373 | 273 |
| Robust | DE + polish | 5/5 | 10.842 | 10.915 | 80% | 52,182 | — |

Objectives are in dB².

- **Mean loss:** every method found the same best value, 10.125, so it is
  very likely the global minimum.
- **Robust loss:** L-BFGS-B and polished DE share the best value, 10.842.
  Gauss–Newton reached stationarity in about a third of L-BFGS-B's calls,
  but its best of 51 starts was 10.995.
- **TRF:** its iterates stay strictly inside the box, so variables that end
  on a bound approach it slowly. That is why 11 runs stop at the call
  budget.
- **Lower bounds:** for the robust loss, the unrestricted correction bounds
  the objective at 7.03 dB². For this seat set, no shared correction can
  bring the worst-seat RMSE below 4.06 dB.

[Solver study summary](results/solvers/summary.csv) · [Endpoint distribution](results/solvers/endpoints.png) · [Multistart curves](results/solvers/multistart.png) · [All convergence traces](results/solvers/convergence_all.png)

### Initialization and temperature

| Experiment | Result |
| --- | --- |
| Temperature continuation | The selected 32 → 8 → 2 dB² schedule improved the final objective on 2 of 5 starts and used more calls on all five. Median calls rose from 126 to 233. [Run results](results/ablation/continuation_runs.csv) |
| Peak-informed initialization | Peak placement lowered the starting objective against the median random-center start on 9 of 9 spatial splits and lowered the final objective on 4 of 9. It used a median of 16 more calls in the paired comparison. [Per-split results](results/initialization/summary.csv) |

### Extended studies

| Study | Result |
| --- | --- |
| Filter count (2–12 filters, 12 rotated splits of 20 seats) | Median held-out pooled RMSE for mean EQ fell from 5.62 dB (2 filters) to 5.11 (4), 4.93 (6), and 4.83 dB (10), then rose to 4.84 dB (12). The median combined boost grew from 5.2 to 9.7 dB, and calls grew from 33 to 905. Six to ten filters is the useful range. [Summary](results/filter_count/summary.csv) · [Figure](results/filter_count/accuracy_vs_filters.png) |
| Measurement noise (0.5–4 dB per frequency) | The fitted EQ curve changed by a median of 0.26–0.50 dB RMS. Median held-out pooled RMSE changed by at most 0.004 dB, and worst-seat RMSE by at most 0.011 dB. The fit averages over 20 seats and 128 frequencies, and its scatter mainly reflects switching between nearby local minima. [Summary](results/sensitivity/summary.csv) · [Figure](results/sensitivity/sensitivity.png) |
| Microphone placement error (5 and 10 cm) | Using measured neighbors instead of the true training positions changed the EQ curve by 0.40–0.57 dB RMS. Median held-out pooled RMSE changed by less than 0.01 dB, and worst-seat RMSE by at most 0.022 dB. |
| Frequency weighting (uniform, ERB-rate, linear Hz) | Fitting with ERB weights did not beat the uniform fit even when both were scored with ERB weights: 4 of 12 wins, +0.013 dB median. Linear-Hz weighting, which mimics raw FFT bins, was worse under every scoring rule. [Summary](results/weighting/summary.csv) · [Paired](results/weighting/paired.csv) |
| 50 Hz–16 kHz band (1/6-octave smoothing) | Held-out pooled RMSE fell from 4.56 dB to 3.07 dB with 6 filters and 2.42 dB with 10, for 20 training seats. Smoothing the fitting data at 50–500 Hz did not help (4.93 → 5.00 dB). [Summary](results/wideband/summary.csv) · [Figure](results/wideband/wideband_responses.png) |
| Audio rendering | Nine 48 kHz WAV files: a synthesized dry clip, and four seats (center, worst training, median held-out, worst held-out) with and without mean EQ at matched loudness. [Files and seat RMSE](results/audio/manifest.json) |

The [project record](PROJECT_RECORD.md) includes the result audit,
scope changes from the proposal and limitations. The [original research
plan](PROJECT_SPEC.md) outlines the planned experiments.

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). From the project root,
run these commands to recreate the environment, obtain the data, and verify the setup.

macOS or Linux:

```bash
uv sync --locked --python 3.13
.venv/bin/room-eq-data
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/room-eq-smoke
```

Windows (PowerShell):

```powershell
uv sync --locked --python 3.13 --cache-dir .uv-cache
.\.venv\Scripts\room-eq-data.exe
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\room-eq-smoke.exe
```

The data command requires curl. It downloads the 995.8 MB MeshRIR single-source
NumPy archive, resumes partial downloads, checks the published MD5, and validates
the response layout. With the archive already installed, add `--verify-only` to
check the local copy. The loader reads measurements directly from the ZIP.
Without the archive, the test suite skips its five data-dependent tests.
The [tests workflow](.github/workflows/tests.yml) runs the suite on Linux,
macOS and Windows.

MeshRIR is by Shoichi Koyama, Tomoya Nishida, Keisuke Kimura, Takumi Abe, Natsuki Ueno,
and Jesper Brunnström and is licensed under CC BY 4.0. The pinned release is
v1.2 and the archive lives at `data/raw/S1-M3969_npy.zip`.
[Dataset release](https://zenodo.org/records/10852693) · [Dataset documentation and license](https://www.sh01.org/MeshRIR/)

## Run individual experiments

The commands below use `python` for the environment interpreter:
`.venv/bin/python` on macOS and Linux, `.\.venv\Scripts\python.exe` on Windows.
Every module accepts `--archive` and `--output`. The extended studies also
accept `--config` (default [configs/extended.yaml](configs/extended.yaml)).

| Command | Writes | Run time* |
| --- | --- | ---: |
| `python -m room_eq.smoke` | `results/smoke/` | 3 s |
| `python -m room_eq.experiments` | `results/main/` | 15 s |
| `python -m room_eq.ablation` (after `experiments`) | `results/ablation/` | 3 s |
| `python -m room_eq.peak_ablation` (after `experiments`) | `results/initialization/` | 5 s |
| `python -m room_eq.solver_study` | `results/solvers/` | 2 min |
| `python -m room_eq.spatial_cv` | `results/spatial_cv/` | 3 min |
| `python -m room_eq.filter_count` | `results/filter_count/` | 45 s |
| `python -m room_eq.sensitivity` | `results/sensitivity/` | 2 min |
| `python -m room_eq.weighting` | `results/weighting/` | 15 s |
| `python -m room_eq.wideband` | `results/wideband/` | 50 s |
| `python -m room_eq.audio_demo` | `results/audio/` | 5 s |
| `python -m room_eq.digest` | `results/key_results.json`, `results/KEY_RESULTS.md` | 1 s |

\*On an Apple M1 Pro.

### Smoke experiment

The default [configuration](configs/smoke.yaml) fits six peaking filters over
50–500 Hz using nine training positions and evaluates them on twelve disjoint
positions on the same MeshRIR plane. A single training-derived level reference is
applied across seats. The random split checks the pipeline for nearby unmeasured
positions. Use spatially separated holdouts for the main experiment.

The run writes `summary.json`, `filters.csv`, `seats.csv`, `spectra.npz`, and
`responses.png` under `results/smoke/`. The reported combined boost is a
diagnostic. The optimizer enforces individual filter bounds.

### Solver and spatial experiments

[The main configuration](configs/main.yaml) uses two protocols on the middle
MeshRIR plane:

- The matched solver benchmark uses the smoke split, five shared starts, the
  mean and robust objectives, and the same box bounds and projected-gradient
  tolerance for L-BFGS-B and generalized Gauss–Newton.
- The spatial experiment reserves the 126 positions at x ≥ 0.25 m and draws
  nested sets of 3, 10, and 20 positions at x ≤ 0 m using three seeds.
  The center position supplies the common level reference and the single-seat
  baseline. L-BFGS-B uses three starts per objective, and the lowest
  training objective determines which fit to report.
  The robust loss sweeps alpha from 0 to 1 at a fixed temperature of 2 dB².

The command saves split IDs and configuration in `results/main/manifest.json`.
See `solver_summary.csv` for the matched comparison, `runs.jsonl` for fits and
convergence traces, and `scores.csv` for training and held-out metrics.
Reported evaluation counts refer to joint objective and gradient calls.
Gauss–Newton also evaluates curvature at its trial points, tracked separately.

### Continuation and initialization ablations

[The ablation configuration](configs/ablation.yaml) defines the candidate
schedules and pilot seeds. The pilot reads only the matched training seats.
The selected schedule and fixed-temperature fits use the same five starts,
Gauss–Newton implementation, final temperature, and total evaluation cap.
The paired CSV reports robust minus mean RMSE for each spatial seed and
training count.

The peak-informed start places six cuts at separated positive peaks of the
median training response. It is compared with five seeded random-center
starts with matched initial gains and Q and with a separate near-flat
reference, all with the same robust objective and Gauss–Newton settings.

### Extended studies

All settings live in [configs/extended.yaml](configs/extended.yaml). Fitting
settings (band, bounds, regularization, tolerance and budget) are shared with
the main configuration unless a study states otherwise.

- **Solver study** ([solver_study.py](src/room_eq/solver_study.py)):
  - local methods: Gauss–Newton, L-BFGS-B, and SciPy `least_squares(method="trf")`, the bounded counterpart of Levenberg–Marquardt
  - starts: 51 per local method on the matched split
  - global baseline: SciPy differential evolution with a 60,000-call budget, with and without an L-BFGS-B polish
  - lower bounds: from [bounds.py](src/room_eq/bounds.py)
  - TRF stops on the shared projected-gradient test, checked at every accepted iterate.
- **Rotating holdout** ([spatial_cv.py](src/room_eq/spatial_cv.py)):
  - splits: four test strips × ten seeds × {3, 10, 20} training positions
  - fits: single-seat, mean, and the robust alpha sweep, plus single-seat controls at a random and at the farthest training seat
  - statistics: paired deltas with sign tests, Wilcoxon tests, and medians with 95% intervals from a bootstrap that resamples (strip, seed) clusters
- **Filter count** ([filter_count.py](src/room_eq/filter_count.py)):
  - 2–12 filters on 12 rotated splits of 20 seats
  - matched-split solver cost for each filter count
- **Sensitivity** ([sensitivity.py](src/room_eq/sensitivity.py)):
  - Gaussian dB noise on the training responses
  - placement jitter that swaps each training position for a measured one 5 or 10 cm away
  - each perturbation is refit and scored on clean data
- **Weighting** ([weighting.py](src/room_eq/weighting.py)):
  - uniform, ERB-rate and linear-Hz frequency weights
  - each weighting is used for fitting and for scoring, giving a full matrix
- **Wideband** ([wideband.py](src/room_eq/wideband.py)):
  - 50 Hz–16 kHz on 256 points with 1/6-octave power smoothing, using 6 or 10 filters
  - a check of smoothing at 50–500 Hz
- **Audio** ([audio_demo.py](src/room_eq/audio_demo.py)):
  - a deterministic synthesized dry clip, so no licensing issues
  - the fitted mean EQ is applied before convolution with measured responses
  - each EQ clip is RMS-matched to its no-EQ version, with one common gain to avoid clipping

## Reproducing results and documents

After installing dependencies and obtaining the dataset, run this command
from the project root:

```bash
.venv/bin/python scripts/reproduce.py          # macOS / Linux, about 10 minutes
.\.venv\Scripts\python.exe scripts\reproduce.py # Windows
```

The command verifies the archive, regenerates every study in dependency
order, and refreshes the key-results digest. Add `--core` to run only the
original four studies (under a minute).

**Determinism.**

- **Same platform:** objective values and acoustic metrics repeat exactly.
- **Across machines:** floating-point and BLAS differences can change the
  number of iterations a solver takes, and occasionally the stationary
  point it reaches.
- **Checked example:** an earlier Windows run and the committed Apple
  Silicon run agree on every RMSE and on all 20 matched benchmark
  objectives. But their L-BFGS-B median calls were 399/353 and 443/374, and
  one continuation start ended at 12.500 rather than 12.167 dB², so that
  comparison read 1 of 5 instead of 2 of 5.
- **Which values are committed:** the results in this repository come from
  the Apple M1 Pro run recorded in
  [results/key_results.json](results/key_results.json).

The [course report](report/room_equalization.pdf) describes the methods and
results. For a 17-minute presentation, use the [slide deck](presentation/room_equalization_slides.pdf)
and [timed notes](presentation/speaker_notes.txt). With pdfLaTeX and Latin
Modern fonts installed, rebuild the documents after generating the results:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report report/room_equalization.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report report/room_equalization.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=presentation presentation/room_equalization_slides.tex
```
