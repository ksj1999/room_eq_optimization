"""Sensitivity of fitted EQ to measurement noise and microphone placement.

Two perturbations of the training measurements, each refit from the same
starts and scored on the clean training positions and the clean holdout:

* noise: independent Gaussian errors (sigma dB) added to every training
  seat and frequency of the dB response;
* jitter: each training position is replaced by a measured position a fixed
  distance away inside the training region, which models microphone
  placement error with real responses instead of synthetic noise.

The level reference stays at the true anchor measurement so that only the
EQ changes. Stability is reported as the RMS change of the EQ curve (dB)
relative to the unperturbed fit, which is invariant to filter ordering.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from room_eq.biquad import response_db
from room_eq.common import (
    Plane, fit_best, load_configs, make_objective, standard_starts, weighted_metrics, write_json,
)
from room_eq.data import ARCHIVE, SAMPLE_RATE
from room_eq.experiments import ORIENTATIONS, spatial_splits


def jittered_positions(receivers, plane_ids, train, region, distance, rng):
    """Replace each training receiver with a region receiver at ``distance``."""
    candidates = plane_ids[region]
    coordinates = receivers[candidates, :2]
    chosen = []
    for index in train:
        gap = np.linalg.norm(coordinates - receivers[index, :2], axis=1)
        options = candidates[np.abs(gap - distance) < 1e-3]
        unused = [option for option in options if option not in chosen]
        pool = unused or list(options)
        if not pool:
            raise ValueError(f"No receiver at {distance} m from {index} inside the training region")
        chosen.append(int(rng.choice(pool)))
    return np.array(chosen)


def training_region(receivers, plane_ids, config, orientation):
    axis, sign = ORIENTATIONS[orientation]
    return sign * receivers[plane_ids, axis] <= config["max_training_x_m"]


def sorted_parameter_change(parameters, clean):
    """Median absolute change after ordering filters by center frequency."""
    a = np.asarray(parameters).reshape(-1, 3)
    b = np.asarray(clean).reshape(-1, 3)
    a, b = a[np.argsort(a[:, 1])], b[np.argsort(b[:, 1])]
    return {
        "median_gain_change_db": float(np.median(np.abs(a[:, 0] - b[:, 0]))),
        "median_center_change_octaves": float(np.median(np.abs(a[:, 1] - b[:, 1])) / np.log(2)),
        "median_q_change_ratio": float(np.exp(np.median(np.abs(a[:, 2] - b[:, 2])))),
    }


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["sensitivity"]
    plane = Plane(archive, config)
    frequencies = plane.frequencies
    starts = standard_starts(config, config["spatial_starts"])
    alpha = config["primary_robust_alpha"]
    rng = np.random.default_rng(settings["noise_seed"])
    split_config = {**config, "spatial_seeds": settings["seeds"], "training_counts": [settings["train_count"]]}
    rows = []
    for orientation in extended["orientations"]:
        region = training_region(plane.receivers, plane.ids, config, orientation)
        for seed, train, test in spatial_splits(plane.receivers, split_config, orientation):
            reference = float(plane.spectra[int(train[0])].mean())
            clean_train = plane.stack(train) - reference
            test_db = plane.stack(test) - reference
            conditions = [("none", 0.0, 0, clean_train, train)]
            for sigma in settings["noise_db"]:
                for draw in range(settings["draws"]):
                    noisy = clean_train + rng.normal(0, sigma, clean_train.shape)
                    conditions.append(("noise", sigma, draw, noisy, train))
            for distance in settings["jitter_m"]:
                for draw in range(settings["draws"]):
                    moved = jittered_positions(plane.receivers, plane.ids, train, region, distance, rng)
                    conditions.append(("jitter", distance, draw, plane.stack(moved) - reference, moved))
            clean_fits = {}
            for kind, level, draw, data, used in conditions:
                for method, method_alpha in (("mean", 1.0), ("robust", alpha)):
                    best = fit_best(make_objective(data, frequencies, config, method_alpha), starts, config)
                    eq = response_db(best["parameters"], frequencies, SAMPLE_RATE)
                    if kind == "none":
                        clean_fits[method] = (best["parameters"], eq)
                    clean_parameters, clean_eq = clean_fits[method]
                    row = {
                        "orientation": orientation, "seed": seed, "train_count": len(train),
                        "perturbation": kind, "level": level, "draw": draw, "method": method,
                        "objective": best["objective"], "all_stationary": best["all_stationary"],
                        "moved_ids": used.tolist() if kind == "jitter" else None,
                        "eq_change_rms_db": float(np.sqrt(np.mean((eq - clean_eq) ** 2))),
                        **sorted_parameter_change(best["parameters"], clean_parameters),
                    }
                    for name, values in (("train", clean_train), ("test", test_db)):
                        row.update({f"{name}_{key}": value for key, value in weighted_metrics(values + eq).items()})
                    rows.append(row)
    frame = pd.DataFrame(rows)
    keys = ["orientation", "seed", "method"]
    clean = frame[frame["perturbation"] == "none"][keys + ["test_pooled_rmse_db", "test_worst_seat_rmse_db"]]
    frame = frame.merge(clean, on=keys, suffixes=("", "_clean"))
    for metric in ("test_pooled_rmse_db", "test_worst_seat_rmse_db"):
        frame[f"{metric}_change"] = frame[metric] - frame[f"{metric}_clean"]
    summary = frame.groupby(["perturbation", "level", "method"]).agg(
        fits=("objective", "size"), all_stationary=("all_stationary", "all"),
        median_eq_change_rms_db=("eq_change_rms_db", "median"),
        q90_eq_change_rms_db=("eq_change_rms_db", lambda v: v.quantile(0.9)),
        median_test_pooled_rmse_db=("test_pooled_rmse_db", "median"),
        median_test_pooled_change_db=("test_pooled_rmse_db_change", "median"),
        median_test_worst_change_db=("test_worst_seat_rmse_db_change", "median"),
        median_gain_change_db=("median_gain_change_db", "median"),
        median_center_change_octaves=("median_center_change_octaves", "median"),
    ).reset_index()

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {**plane.provenance(archive), "config": config, "sensitivity": settings,
                                          "orientations": extended["orientations"]})
    frame.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    plot(output, frame)
    print(f"Saved {len(frame)} perturbed fits to {output}")


def plot(output, frame):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for column, (kind, unit) in enumerate((("noise", "Noise σ (dB)"), ("jitter", "Placement error (m)"))):
        subset = frame[frame["perturbation"].isin(["none", kind])]
        for method, group in subset.groupby("method"):
            by_level = group.groupby("level")
            for row, (metric, label) in enumerate((
                ("eq_change_rms_db", "EQ curve change, RMS (dB)"),
                ("test_pooled_rmse_db_change", "Held-out pooled RMSE change (dB)"),
            )):
                medians = by_level[metric].median()
                axes[row, column].plot(medians.index, medians, "o-", label=method)
                axes[row, column].fill_between(medians.index, by_level[metric].quantile(0.25),
                                               by_level[metric].quantile(0.75), alpha=0.15)
                axes[row, column].set(xlabel=unit, ylabel=label)
        axes[0, column].set_title(f"Stability under {kind}")
        axes[1, column].set_title(f"Clean-holdout effect of {kind}")
        axes[1, column].axhline(0, color="0.4", linestyle="--", linewidth=1)
        axes[0, column].legend()
    figure.savefig(output / "sensitivity.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/sensitivity"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
