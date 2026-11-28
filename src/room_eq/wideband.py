"""Wideband extension (50 Hz to 16 kHz) and a smoothing check at 50-500 Hz.

Wideband: responses are power-averaged over 1/6-octave bands on 256
log-spaced frequencies, fitted with 6 or 10 peaking filters whose centers
span the whole band, and scored on the same smoothed grid. Above a few
hundred hertz the 5 cm grid no longer samples the sound field densely, so
spatial variation dominates and the test measures how much a shared
correction can still do.

Smoothing check: fitting on 1/6-octave smoothed 50-500 Hz responses and
scoring on the unsmoothed responses used everywhere else.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from room_eq.biquad import response_db
from room_eq.common import (
    Plane, dense_boost, fit_best, load_configs, make_objective, standard_starts, weighted_metrics, write_json,
)
from room_eq.data import ARCHIVE, SAMPLE_RATE, MeshRIR


def fit_rows(condition, plane, score_plane, train, test, config_k, config, orientation, seed):
    """Fit single-seat, mean and robust EQ on ``plane`` and score on ``score_plane``."""
    frequencies = plane.frequencies
    reference = float(plane.spectra[int(train[0])].mean())
    score_reference = float(score_plane.spectra[int(train[0])].mean())
    train_db = plane.stack(train) - reference
    score_train = score_plane.stack(train) - score_reference
    score_test = score_plane.stack(test) - score_reference
    starts = standard_starts(config_k, config["spatial_starts"])
    base = {"condition": condition, "orientation": orientation, "seed": seed, "train_count": len(train),
            "filter_count": config_k["filter_count"]}
    rows = [_score({**base, "method": "no_eq"}, None, score_train, score_test, score_plane.frequencies)]
    for method, responses, alpha in (
        ("single_seat", train_db[:1], 1.0), ("mean", train_db, 1.0),
        ("robust", train_db, config["primary_robust_alpha"]),
    ):
        best = fit_best(make_objective(responses, frequencies, config, alpha), starts, config_k)
        rows.append(_score({**base, "method": method, "objective": best["objective"],
                            "all_stationary": best["all_stationary"], "best_calls": best["nfev"],
                            "parameters": np.round(best["parameters"], 8).tolist()},
                           best["parameters"], score_train, score_test, score_plane.frequencies))
    return rows


def _score(row, parameters, train_db, test_db, frequencies):
    eq = 0 if parameters is None else response_db(parameters, frequencies, SAMPLE_RATE)
    row["max_combined_boost_db"] = 0.0 if parameters is None else dense_boost(parameters)
    for name, data in (("train", train_db), ("test", test_db)):
        row.update({f"{name}_{key}": value for key, value in weighted_metrics(data + eq).items()})
    return row


def run(archive, output, config_path):
    from room_eq.experiments import spatial_splits

    config, extended = load_configs(config_path)
    settings = extended["wideband"]
    dataset = MeshRIR(archive)
    fraction = settings["octave_fraction"]
    wide = Plane(archive, config, band_hz=settings["band_hz"], frequency_count=settings["frequency_count"],
                 octave_fraction=fraction, dataset=dataset)
    narrow_raw = Plane(archive, config, dataset=dataset)
    narrow_smooth = Plane(archive, config, octave_fraction=fraction, dataset=dataset)
    split_config = {**config, "spatial_seeds": settings["seeds"], "training_counts": settings["training_counts"]}
    rows = []
    for orientation in extended["orientations"]:
        for seed, train, test in spatial_splits(wide.receivers, split_config, orientation):
            for count in settings["filter_counts"]:
                config_k = {**config, "band_hz": settings["band_hz"], "frequency_count": settings["frequency_count"],
                            "filter_count": count}
                rows += fit_rows("wideband", wide, wide, train, test, config_k, config, orientation, seed)
            rows += fit_rows("narrow_raw_fit", narrow_raw, narrow_raw, train, test, config, config, orientation, seed)
            rows += fit_rows("narrow_smoothed_fit", narrow_smooth, narrow_raw, train, test, config, config,
                             orientation, seed)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["condition", "filter_count", "train_count", "method"]).agg(
        splits=("test_pooled_rmse_db", "size"),
        median_train_pooled_rmse_db=("train_pooled_rmse_db", "median"),
        median_test_pooled_rmse_db=("test_pooled_rmse_db", "median"),
        median_test_worst_seat_rmse_db=("test_worst_seat_rmse_db", "median"),
        median_boost_db=("max_combined_boost_db", "median"),
        all_stationary=("all_stationary", lambda v: bool(v.dropna().all()) if v.notna().any() else None),
    ).reset_index()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {**wide.provenance(archive), "config": config, "wideband": settings,
                                          "orientations": extended["orientations"]})
    frame.to_csv(output / "scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    plot(output, wide, frame)
    print(f"Saved {len(frame)} wideband and smoothing rows to {output}")


def plot(output, wide, frame):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    subset = frame[(frame["condition"] == "wideband") & (frame["orientation"] == "+x") & (frame["seed"] == 101)
                   & (frame["train_count"] == frame["train_count"].max())]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, layout="constrained")
    first = subset.iloc[0]
    from room_eq.experiments import spatial_splits
    from room_eq.common import load_configs
    config, extended = load_configs()
    split_config = {**config, "spatial_seeds": [101], "training_counts": [int(first["train_count"])]}
    _, train, test = next(spatial_splits(wide.receivers, split_config, "+x"))
    reference = float(wide.spectra[int(train[0])].mean())
    test_db = wide.stack(test) - reference
    panels = [("No EQ", None)]
    for count in sorted(subset["filter_count"].unique()):
        row = subset[(subset["filter_count"] == count) & (subset["method"] == "mean")].iloc[0]
        panels.append((f"Mean EQ, {count} filters", np.asarray(row["parameters"])))
    for ax, (title, parameters) in zip(axes, panels):
        eq = 0 if parameters is None else response_db(parameters, wide.frequencies, SAMPLE_RATE)
        ax.semilogx(wide.frequencies, (test_db + eq).T, color="#3777a8", alpha=0.08)
        ax.semilogx(wide.frequencies, (test_db + eq).mean(axis=0), color="#17405c", linewidth=2)
        ax.axhline(0, color="0.35", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Frequency (Hz)")
    axes[0].set_ylabel("Held-out response re target (dB, 1/6 octave)")
    figure.savefig(output / "wideband_responses.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/wideband"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
