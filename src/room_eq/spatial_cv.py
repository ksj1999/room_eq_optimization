"""Rotating spatial holdout: four test strips, ten nested training draws each.

The original protocol reserves the x >= 0.25 m strip. Here each of the four
edge strips of the middle plane takes a turn as the fixed 126-position test
block, with training drawn from the opposite half (a 25 cm gap). Every split
fits single-seat, mean, and robust EQ for the full alpha sweep, exactly as
in the main experiment, and records unrestricted lower bounds for the
training seats. The +x strip with seeds 101, 202 and 303 repeats the main
experiment.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from room_eq.biquad import response_db
from room_eq.bounds import unrestricted_bounds
from room_eq.common import (
    Plane, cluster_bootstrap_median, dense_boost, fit_best, load_configs, make_objective, standard_starts,
    weighted_metrics, write_json, write_jsonl,
)
from room_eq.data import ARCHIVE, SAMPLE_RATE
from room_eq.experiments import ORIENTATIONS, compare_split, spatial_splits

COMPARISONS = {
    "robust_minus_mean": "robust",
    "single_minus_mean": "single_seat",
    "single_random_minus_mean": "single_random",
    "single_far_minus_mean": "single_far",
}


def single_seat_controls(plane, orientation, seed, train, train_db, test_db, reference, config, starts):
    """Single-seat fits at a random training seat and at the farthest one.

    The anchor single-seat baseline always uses the plane center, which is
    the training position nearest every test strip. These controls separate
    the effect of fitting one seat from the effect of where that seat is.
    """
    axis, sign = ORIENTATIONS[orientation]
    coordinate = sign * plane.receivers[train, axis]
    rows = []
    for method, position in (("single_random", 1), ("single_far", int(np.argmin(coordinate)))):
        best = fit_best(make_objective(train_db[position:position + 1], plane.frequencies, config, 1.0),
                        starts, config)
        eq = response_db(best["parameters"], plane.frequencies, SAMPLE_RATE)
        row = {
            "study": "spatial", "seed": seed, "train_count": len(train), "test_count": len(test_db),
            "level_reference_db": reference, "method": method, "alpha": 1.0, "solver": "lbfgsb",
            "best_start": best["start"], "stationary": best["stationary"],
            "max_combined_boost_db": dense_boost(best["parameters"]),
            "training_pooled_rmse_floor_db": float(np.sqrt(train_db.var(axis=0).mean())),
            "single_seat_id": int(train[position]),
            "single_seat_gap_m": float(config["min_test_x_m"] - coordinate[position]),
            "orientation": orientation,
        }
        for name, data in (("train", train_db), ("test", test_db)):
            row.update({f"{name}_{key}": value for key, value in weighted_metrics(data + eq).items()})
        rows.append(row)
    return rows


def paired(scores, alpha):
    keys = ["orientation", "seed", "train_count"]
    metrics = [f"{split}_{metric}_rmse_db" for split in ("train", "test") for metric in ("pooled", "worst_seat")]
    mean = scores[scores["method"] == "mean"][keys + metrics]
    frames = []
    for label, method in COMPARISONS.items():
        subset = scores[scores["method"] == method]
        if method == "robust":
            subset = subset[subset["alpha"] == alpha]
        pairs = mean.merge(subset[keys + metrics], on=keys, suffixes=("_mean", "_other"), validate="one_to_one")
        for metric in metrics:
            pairs[f"{metric}_delta"] = pairs[f"{metric}_other"] - pairs[f"{metric}_mean"]
        pairs.insert(0, "comparison", label)
        frames.append(pairs)
    return pd.concat(frames, ignore_index=True)


def summarize(pairs, draws, seed):
    rows = []
    for (comparison, orientation, count), group in [
        *pairs.groupby(["comparison", "orientation", "train_count"]),
        *(((c, "all", n), g) for (c, n), g in pairs.groupby(["comparison", "train_count"])),
        *(((c, o, "all"), g) for (c, o), g in pairs.groupby(["comparison", "orientation"])),
        *(((c, "all", "all"), g) for c, g in pairs.groupby("comparison")),
    ]:
        for metric in ("train_worst_seat_rmse_db_delta", "test_worst_seat_rmse_db_delta",
                       "train_pooled_rmse_db_delta", "test_pooled_rmse_db_delta"):
            values = group[metric].to_numpy()
            low, high = cluster_bootstrap_median(group, metric, ["orientation", "seed"], draws, seed)
            nonzero = values[values != 0]
            rows.append({
                "comparison": comparison, "orientation": orientation, "train_count": count,
                "metric": metric, "pairs": len(values), "wins": int((values < 0).sum()),
                "median_delta_db": float(np.median(values)), "ci95_low": low, "ci95_high": high,
                "sign_test_p": float(binomtest(int((nonzero < 0).sum()), len(nonzero)).pvalue) if len(nonzero) else None,
                "wilcoxon_p": float(wilcoxon(values).pvalue) if len(nonzero) >= 6 else None,
            })
    return pd.DataFrame(rows)


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["spatial_cv"]
    plane = Plane(archive, config)
    starts = standard_starts(config, config["spatial_starts"])
    split_config = {**config, "spatial_seeds": settings["seeds"]}
    runs, scores, splits, bounds = [], [], [], []
    for orientation in extended["orientations"]:
        for seed, train, test in spatial_splits(plane.receivers, split_config, orientation):
            anchor = int(train[0])
            reference = float(plane.spectra[anchor].mean())
            train_db, test_db = plane.stack(train) - reference, plane.stack(test) - reference
            before_runs, before_scores = len(runs), len(scores)
            compare_split("spatial", seed, train_db, test_db, reference, plane.frequencies,
                          config, starts, runs, scores)
            for row in runs[before_runs:]:
                row["orientation"] = orientation
                row.pop("history")
            for row in scores[before_scores:]:
                row["orientation"] = orientation
            scores.extend(single_seat_controls(plane, orientation, seed, train, train_db, test_db,
                                               reference, config, starts))
            bounds.append({
                "orientation": orientation, "seed": seed, "train_count": len(train),
                **unrestricted_bounds(train_db, None, config["primary_robust_alpha"],
                                      config["temperature_db_squared"]),
            })
            splits.append({"orientation": orientation, "seed": seed, "anchor": anchor,
                           "train_ids": train.tolist(), "test_ids": test.tolist()})
    scores = pd.DataFrame(scores)
    bounds = pd.DataFrame(bounds)
    pairs = paired(scores, config["primary_robust_alpha"])
    summary = summarize(pairs, settings["bootstrap_draws"], settings["bootstrap_seed"])

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {
        **plane.provenance(archive), "config": config, "spatial_cv": settings,
        "orientations": extended["orientations"], "splits": splits,
    })
    write_jsonl(output / "runs.jsonl", runs)
    scores.to_csv(output / "scores.csv", index=False)
    bounds.to_csv(output / "bounds.csv", index=False)
    pairs.to_csv(output / "paired.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    plot(output, scores, pairs, config["primary_robust_alpha"])
    print(f"Saved {len(scores)} metric rows over {len(splits)} splits to {output}")


def plot(output, scores, pairs, alpha):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    methods = {"no_eq": "No EQ", "single_seat": "Single (center)", "single_far": "Single (farthest)",
               "mean": "Mean", "robust": f"Robust (α={alpha:g})"}
    figure, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, layout="constrained")
    for column, (orientation, subset) in enumerate(scores.groupby("orientation", sort=False)):
        for method, label in methods.items():
            rows = subset[subset["method"] == method]
            if method == "robust":
                rows = rows[rows["alpha"] == alpha]
            for row_index, metric in enumerate(("pooled", "worst_seat")):
                group = rows.groupby("train_count")[f"test_{metric}_rmse_db"]
                medians = group.median()
                ax = axes[row_index, column]
                ax.plot(medians.index, medians, "o-", label=label)
                ax.fill_between(medians.index, group.quantile(0.25), group.quantile(0.75), alpha=0.15)
                ax.set_xticks(medians.index)
        axes[0, column].set_title(f"Test strip {orientation}")
        axes[1, column].set_xlabel("Training positions")
    axes[0, 0].set_ylabel("Held-out pooled RMSE (dB)")
    axes[1, 0].set_ylabel("Held-out worst-seat RMSE (dB)")
    axes[0, 0].legend(fontsize=8)
    figure.savefig(output / "holdout_by_orientation.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True, layout="constrained")
    for ax, comparison, title in zip(axes, COMPARISONS, (
            f"Robust (α={alpha:g}) minus mean", "Single (center) minus mean",
            "Single (random seat) minus mean", "Single (farthest seat) minus mean")):
        subset = pairs[pairs["comparison"] == comparison]
        counts = sorted(subset["train_count"].unique())
        for offset, (split, color) in enumerate((("train", "#3d76a3"), ("test", "#9b4b30"))):
            data = [subset[subset["train_count"] == n][f"{split}_worst_seat_rmse_db_delta"] for n in counts]
            positions = np.arange(len(counts)) * 3 + offset
            parts = ax.boxplot(data, positions=positions, widths=0.8, patch_artist=True, showfliers=False)
            for patch in parts["boxes"]:
                patch.set(facecolor=color, alpha=0.35)
            ax.scatter(np.repeat(positions, [len(d) for d in data]), np.concatenate(data), s=6, color=color,
                       alpha=0.5, label="Training seats" if split == "train" else "Held-out seats")
        ax.axhline(0, color="0.3", linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(len(counts)) * 3 + 0.5, counts)
        ax.set(title=title, xlabel="Training positions")
    axes[0].set_ylabel("Worst-seat RMSE difference (dB)")
    axes[0].legend()
    figure.savefig(output / "paired_worst_seat.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/spatial_cv"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
