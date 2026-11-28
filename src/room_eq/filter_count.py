"""Filter-count study: accuracy, headroom and cost for K = 2 ... 12 biquads.

Spatial part: every orientation of the rotating holdout with three nested
training draws of 20 positions; mean and robust EQ fitted by L-BFGS-B from
three starts. Solver part: the matched nine-seat split with five starts for
both generalized Gauss–Newton and L-BFGS-B, to measure cost against K.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from room_eq.biquad import response_db
from room_eq.common import (
    Plane, dense_boost, fit_best, load_configs, make_objective, standard_starts, weighted_metrics, write_json,
)
from room_eq.data import ARCHIVE, SAMPLE_RATE
from room_eq.experiments import spatial_splits
from room_eq.smoke import select_receivers
from room_eq.solvers import generalized_gauss_newton, lbfgsb


def score_row(base, parameters, train_db, test_db, frequencies):
    eq = 0 if parameters is None else response_db(parameters, frequencies, SAMPLE_RATE)
    row = dict(base)
    row["max_combined_boost_db"] = 0.0 if parameters is None else dense_boost(parameters)
    for name, data in (("train", train_db), ("test", test_db)):
        row.update({f"{name}_{key}": value for key, value in weighted_metrics(data + eq).items()})
    return row


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["filter_count"]
    plane = Plane(archive, config)
    frequencies = plane.frequencies
    alpha = config["primary_robust_alpha"]
    rows = []

    split_config = {**config, "spatial_seeds": settings["seeds"], "training_counts": [settings["train_count"]]}
    spatial = [
        (orientation, seed, train, test)
        for orientation in extended["orientations"]
        for seed, train, test in spatial_splits(plane.receivers, split_config, orientation)
    ]
    for orientation, seed, train, test in spatial:
        reference = float(plane.spectra[int(train[0])].mean())
        train_db, test_db = plane.stack(train) - reference, plane.stack(test) - reference
        base = {"study": "spatial", "orientation": orientation, "seed": seed, "train_count": len(train)}
        rows.append(score_row({**base, "filter_count": 0, "method": "no_eq"}, None, train_db, test_db, frequencies))
        for count in settings["counts"]:
            config_k = {**config, "filter_count": count}
            starts = standard_starts(config_k, config["spatial_starts"])
            for method, method_alpha in (("mean", 1.0), ("robust", alpha)):
                best = fit_best(make_objective(train_db, frequencies, config, method_alpha), starts, config_k)
                rows.append(score_row({
                    **base, "filter_count": count, "method": method, "solver": "lbfgsb",
                    "objective": best["objective"], "all_stationary": best["all_stationary"],
                    "best_calls": best["nfev"], "total_calls": best["total_nfev"],
                }, best["parameters"], train_db, test_db, frequencies))

    train, test, _ = select_receivers(plane.receivers, config["train_count"], config["test_count"], config["seed"])
    train_db, test_db = plane.stack(train), plane.stack(test)
    reference = float(train_db.mean())
    train_db, test_db = train_db - reference, test_db - reference
    solver_rows = []
    for count in settings["counts"]:
        config_k = {**config, "filter_count": count}
        starts = standard_starts(config_k)
        for method, method_alpha in (("mean", 1.0), ("robust", alpha)):
            objective = make_objective(train_db, frequencies, config, method_alpha)
            for solver in (generalized_gauss_newton, lbfgsb):
                for start in starts:
                    fit = fit_best(objective, [start], config_k, solver)
                    solver_rows.append({
                        "filter_count": count, "method": method, "solver": solver.__name__,
                        "start": start[0], "objective": fit["objective"], "stationary": fit["stationary"],
                        "calls": fit["nfev"], "seconds": fit["seconds"],
                    })

    scores = pd.DataFrame(rows)
    solvers = pd.DataFrame(solver_rows)
    summary = scores[scores["method"] != "no_eq"].groupby(["method", "filter_count"]).agg(
        splits=("test_pooled_rmse_db", "size"),
        median_train_pooled_rmse_db=("train_pooled_rmse_db", "median"),
        median_test_pooled_rmse_db=("test_pooled_rmse_db", "median"),
        median_test_worst_seat_rmse_db=("test_worst_seat_rmse_db", "median"),
        median_boost_db=("max_combined_boost_db", "median"),
        max_boost_db=("max_combined_boost_db", "max"),
        median_best_calls=("best_calls", "median"),
        all_stationary=("all_stationary", "all"),
    ).reset_index()
    no_eq = scores[scores["method"] == "no_eq"]
    summary["median_no_eq_test_pooled_rmse_db"] = no_eq["test_pooled_rmse_db"].median()
    solver_summary = solvers.groupby(["method", "solver", "filter_count"]).agg(
        runs=("objective", "size"), stationary=("stationary", "sum"),
        best_objective=("objective", "min"), median_objective=("objective", "median"),
        median_calls=("calls", "median"), median_seconds=("seconds", "median"),
    ).reset_index()

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {**plane.provenance(archive), "config": config, "filter_count": settings,
                                          "orientations": extended["orientations"],
                                          "matched_train_ids": train, "matched_test_ids": test})
    scores.to_csv(output / "scores.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    solvers.to_csv(output / "solver_runs.csv", index=False)
    solver_summary.to_csv(output / "solver_summary.csv", index=False)
    plot(output, scores, solver_summary)
    print(f"Saved {len(scores)} spatial rows and {len(solvers)} matched solver fits to {output}")


def plot(output, scores, solver_summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fitted = scores[scores["method"] != "no_eq"]
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.8), layout="constrained")
    for method, group in fitted.groupby("method"):
        by_k = group.groupby("filter_count")
        for ax, column, label in zip(
            axes[:3], ("train_pooled_rmse_db", "test_pooled_rmse_db", "test_worst_seat_rmse_db"),
            ("Training pooled RMSE (dB)", "Held-out pooled RMSE (dB)", "Held-out worst-seat RMSE (dB)"),
        ):
            medians = by_k[column].median()
            ax.plot(medians.index, medians, "o-", label=method)
            ax.fill_between(medians.index, by_k[column].quantile(0.25), by_k[column].quantile(0.75), alpha=0.15)
            ax.set(xlabel="Number of filters", ylabel=label)
        medians = by_k["max_combined_boost_db"].median()
        axes[3].plot(medians.index, medians, "o-", label=method)
        axes[3].set(xlabel="Number of filters", ylabel="Max combined boost (dB)")
    no_eq = scores[scores["method"] == "no_eq"]["test_pooled_rmse_db"].median()
    axes[1].axhline(no_eq, color="0.4", linestyle="--", linewidth=1, label="No EQ")
    for ax in axes:
        ax.legend(fontsize=8)
    figure.savefig(output / "accuracy_vs_filters.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for (method, solver), group in solver_summary.groupby(["method", "solver"]):
        style = "o-" if solver == "lbfgsb" else "s--"
        axes[0].plot(group["filter_count"], group["median_calls"], style, label=f"{solver} ({method})")
        axes[1].plot(group["filter_count"], group["best_objective"], style, label=f"{solver} ({method})")
    axes[0].set(xlabel="Number of filters", ylabel="Median calls (matched split)", yscale="log")
    axes[1].set(xlabel="Number of filters", ylabel="Best objective of 5 starts (dB²)")
    axes[0].legend(fontsize=7)
    figure.savefig(output / "cost_vs_filters.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/filter_count"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
