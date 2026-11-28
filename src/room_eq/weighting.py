"""Frequency weighting study: uniform, ERB-rate and linear-Hz weights.

Each weighting is used both to fit (mean and robust EQ) and to score, giving
a fit-by-score matrix on the rotating spatial holdout. On the log-spaced
grid, uniform weights give every octave equal weight; ERB weights follow
auditory-filter density, which here rises about fourfold from 50 to 500 Hz;
linear weights reproduce raw FFT-bin density and emphasize the top octave
most. See ``room_eq.common.frequency_weights``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from room_eq.biquad import response_db
from room_eq.common import (
    Plane, dense_boost, fit_best, frequency_weights, load_configs, make_objective, standard_starts,
    weighted_metrics, write_json,
)
from room_eq.data import ARCHIVE, SAMPLE_RATE
from room_eq.experiments import spatial_splits


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["weighting"]
    plane = Plane(archive, config)
    frequencies = plane.frequencies
    schemes = {name: frequency_weights(name, frequencies) for name in settings["schemes"]}
    starts = standard_starts(config, config["spatial_starts"])
    split_config = {**config, "spatial_seeds": settings["seeds"], "training_counts": [settings["train_count"]]}
    rows = []
    for orientation in extended["orientations"]:
        for seed, train, test in spatial_splits(plane.receivers, split_config, orientation):
            reference = float(plane.spectra[int(train[0])].mean())
            train_db, test_db = plane.stack(train) - reference, plane.stack(test) - reference
            fits = [("none", "no_eq", None, None)]
            for fit_scheme, weights in schemes.items():
                for method, alpha in (("mean", 1.0), ("robust", config["primary_robust_alpha"])):
                    best = fit_best(make_objective(train_db, frequencies, config, alpha, weights), starts, config)
                    fits.append((fit_scheme, method, best["parameters"], best))
            for fit_scheme, method, parameters, best in fits:
                eq = 0 if parameters is None else response_db(parameters, frequencies, SAMPLE_RATE)
                for score_scheme, weights in schemes.items():
                    row = {
                        "orientation": orientation, "seed": seed, "train_count": len(train),
                        "fit_weighting": fit_scheme, "score_weighting": score_scheme, "method": method,
                        "objective": None if best is None else best["objective"],
                        "all_stationary": None if best is None else best["all_stationary"],
                        "max_combined_boost_db": 0.0 if parameters is None else dense_boost(parameters),
                    }
                    for name, data in (("train", train_db), ("test", test_db)):
                        row.update({f"{name}_{k}": v for k, v in weighted_metrics(data + eq, weights).items()})
                    rows.append(row)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["method", "fit_weighting", "score_weighting"]).agg(
        splits=("test_pooled_rmse_db", "size"),
        median_test_pooled_rmse_db=("test_pooled_rmse_db", "median"),
        median_test_worst_seat_rmse_db=("test_worst_seat_rmse_db", "median"),
        median_boost_db=("max_combined_boost_db", "median"),
    ).reset_index()
    # Paired: does fitting with a scheme help when scored with that scheme?
    keys = ["orientation", "seed", "method", "score_weighting"]
    uniform = frame[frame["fit_weighting"] == "uniform"][keys + ["test_pooled_rmse_db", "test_worst_seat_rmse_db"]]
    paired = []
    for scheme in schemes:
        if scheme == "uniform":
            continue
        other = frame[frame["fit_weighting"] == scheme][keys + ["test_pooled_rmse_db", "test_worst_seat_rmse_db"]]
        merged = other.merge(uniform, on=keys, suffixes=("", "_uniform_fit"))
        for (method, score), group in merged.groupby(["method", "score_weighting"]):
            for metric in ("test_pooled_rmse_db", "test_worst_seat_rmse_db"):
                delta = group[metric] - group[f"{metric}_uniform_fit"]
                paired.append({"fit_weighting": scheme, "method": method, "score_weighting": score,
                               "metric": metric, "splits": len(delta), "wins": int((delta < 0).sum()),
                               "median_delta_db": float(delta.median())})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {
        **plane.provenance(archive), "config": config, "weighting": settings,
        "weights_at_50_and_500_hz": {k: [float(v[0] * len(v)), float(v[-1] * len(v))] for k, v in schemes.items()},
    })
    frame.to_csv(output / "scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired.csv", index=False)
    plot(output, frequencies, schemes, summary)
    print(f"Saved {len(frame)} weighted score rows to {output}")


def plot(output, frequencies, schemes, summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, weights in schemes.items():
        axes[0].semilogx(frequencies, weights * len(weights), label=name)
    axes[0].set(xlabel="Frequency (Hz)", ylabel="Relative weight per sample", title="Frequency weightings")
    axes[0].legend()
    mean = summary[summary["method"] == "mean"].pivot(
        index="fit_weighting", columns="score_weighting", values="median_test_pooled_rmse_db")
    image = axes[1].imshow(mean.to_numpy(), cmap="viridis")
    axes[1].set_xticks(range(len(mean.columns)), mean.columns)
    axes[1].set_yticks(range(len(mean.index)), mean.index)
    for (i, j), value in np.ndenumerate(mean.to_numpy()):
        axes[1].text(j, i, f"{value:.2f}", ha="center", va="center", color="white")
    axes[1].set(xlabel="Scored with", ylabel="Fitted with",
                title="Mean EQ: median held-out pooled RMSE (dB)")
    figure.colorbar(image, ax=axes[1], shrink=0.8)
    figure.savefig(output / "weighting.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/weighting"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
