"""Collect the headline numbers of every study into one JSON and one Markdown file.

Run after the studies. Every number in results/KEY_RESULTS.md is computed
here from the result tables, so the digest stays in step with the data.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


def _r(value, digits=3):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), digits)


def collect(results):
    key = {}
    smoke = json.loads((results / "smoke/summary.json").read_text(encoding="utf-8"))
    key["smoke"] = {
        "test_pooled_no_eq": _r(smoke["test"]["no_eq"]["pooled_rmse_db"]),
        "test_pooled_mean_eq": _r(smoke["test"]["mean_eq"]["pooled_rmse_db"]),
        "test_worst_no_eq": _r(smoke["test"]["no_eq"]["worst_seat_rmse_db"]),
        "test_worst_mean_eq": _r(smoke["test"]["mean_eq"]["worst_seat_rmse_db"]),
        "solver_calls": smoke["solver"]["nfev"], "solver_success": smoke["solver"]["success"],
    }

    solver = pd.read_csv(results / "main/solver_summary.csv")
    key["matched_benchmark"] = {
        f"{row.method}/{row.solver}": {
            "stationary": f"{row.stationary_runs}/{row.runs}", "median_objective": _r(row.median_objective),
            "best_objective": _r(row.best_objective), "median_calls": _r(row.median_evaluations, 1),
        } for row in solver.itertuples()
    }

    scores = pd.read_csv(results / "main/scores.csv")
    spatial = scores[(scores["study"] == "spatial") & ((scores["method"] != "robust") | (scores["alpha"] == 0.5))]
    table = spatial.groupby(["train_count", "method"])[["test_pooled_rmse_db", "test_worst_seat_rmse_db"]].median()
    key["main_spatial_median_test_rmse"] = {
        f"{count}/{method}": {"pooled": _r(row.test_pooled_rmse_db), "worst": _r(row.test_worst_seat_rmse_db)}
        for (count, method), row in table.iterrows()
    }
    key["main_max_combined_boost_db"] = _r(scores["max_combined_boost_db"].max())

    pairs = pd.read_csv(results / "ablation/paired_spatial.csv")
    key["main_robust_vs_mean"] = {
        "train_worst_wins": f"{int((pairs['train_worst_seat_rmse_db_delta'] < 0).sum())}/{len(pairs)}",
        "test_worst_wins": f"{int((pairs['test_worst_seat_rmse_db_delta'] < 0).sum())}/{len(pairs)}",
        "train_worst_median_delta": _r(pairs["train_worst_seat_rmse_db_delta"].median()),
        "test_worst_median_delta": _r(pairs["test_worst_seat_rmse_db_delta"].median()),
    }

    manifest = json.loads((results / "ablation/manifest.json").read_text(encoding="utf-8"))
    continuation = pd.read_csv(results / "ablation/continuation_runs.csv")
    wide = continuation.pivot(index="start", columns="method", values=["final_objective", "evaluations"])
    key["continuation"] = {
        "chosen_schedule": manifest["chosen_schedule"],
        "continuation_better": f"{int((wide['final_objective']['continuation'] < wide['final_objective']['direct']).sum())}/{len(wide)}",
        "more_calls": f"{int((wide['evaluations']['continuation'] > wide['evaluations']['direct']).sum())}/{len(wide)}",
        "median_calls_direct": _r(wide["evaluations"]["direct"].median(), 1),
        "median_calls_continuation": _r(wide["evaluations"]["continuation"].median(), 1),
        "best_direct": _r(wide["final_objective"]["direct"].min()),
        "best_continuation": _r(wide["final_objective"]["continuation"].min()),
        "all_stationary": bool(continuation["stationary"].all()),
    }

    init = pd.read_csv(results / "initialization/runs.csv")
    init = init[init["study"] == "spatial"]
    grouped = init.groupby(["split_seed", "train_count", "method"])[
        ["initial_objective", "final_objective", "evaluations"]].median().unstack("method")
    key["peak_initialization"] = {
        "initial_better": f"{int((grouped['initial_objective']['peak'] < grouped['initial_objective']['random_centers']).sum())}/{len(grouped)}",
        "final_better": f"{int((grouped['final_objective']['peak'] < grouped['final_objective']['random_centers']).sum())}/{len(grouped)}",
        "median_extra_calls": _r((grouped["evaluations"]["peak"] - grouped["evaluations"]["random_centers"]).median(), 1),
        "all_stationary": bool(pd.read_csv(results / "initialization/runs.csv")["stationary"].all()),
    }

    if (results / "solvers/summary.csv").exists():
        summary = pd.read_csv(results / "solvers/summary.csv")
        bounds = json.loads((results / "solvers/manifest.json").read_text(encoding="utf-8"))["bounds"]
        key["solver_study"] = {
            f"{row.method}/{row.solver}": {
                "runs": int(row.runs), "stationary": int(row.stationary_runs), "best": _r(row.best_objective),
                "median": _r(row.median_objective), "near_best_fraction": _r(row.near_best_fraction),
                "distinct_endpoints": int(row.distinct_endpoints_1e3), "median_calls": _r(row.median_calls, 1),
                "median_calls_to_final": _r(row.median_calls_to_final, 1),
            } for row in summary.itertuples()
        }
        key["solver_study_bounds"] = {name: _r(value, 4) for name, value in bounds.items()}

    if (results / "spatial_cv/summary.csv").exists():
        summary = pd.read_csv(results / "spatial_cv/summary.csv")
        overall = summary[(summary["orientation"] == "all") & (summary["train_count"] == "all")]
        key["spatial_cv_pairs"] = {
            f"{row.comparison}/{row.metric.replace('_rmse_db_delta', '')}": {
                "wins": f"{row.wins}/{row.pairs}", "median": _r(row.median_delta_db, 4),
                "ci95": [_r(row.ci95_low, 4), _r(row.ci95_high, 4)], "sign_test_p": _r(row.sign_test_p, 4),
            } for row in overall.itertuples()
        }
        cv = pd.read_csv(results / "spatial_cv/scores.csv")
        cv = cv[(cv["method"] != "robust") | (cv["alpha"] == 0.5)]
        key["spatial_cv_median_test_rmse"] = {
            f"{orientation}/{method}": {"pooled": _r(row.test_pooled_rmse_db), "worst": _r(row.test_worst_seat_rmse_db)}
            for (orientation, method), row in cv.groupby(["orientation", "method"])[
                ["test_pooled_rmse_db", "test_worst_seat_rmse_db"]].median().iterrows()
        }
        bounds = pd.read_csv(results / "spatial_cv/bounds.csv")
        key["spatial_cv_training_floors"] = {
            str(count): {"pooled_rmse_floor": _r(group["pooled_rmse_floor_db"].median()),
                         "worst_seat_rmse_floor": _r(group["worst_seat_rmse_floor_db"].median())}
            for count, group in bounds.groupby("train_count")
        }

    if (results / "filter_count/summary.csv").exists():
        summary = pd.read_csv(results / "filter_count/summary.csv")
        key["filter_count"] = {
            f"{row.method}/K={row.filter_count}": {
                "train_pooled": _r(row.median_train_pooled_rmse_db), "test_pooled": _r(row.median_test_pooled_rmse_db),
                "test_worst": _r(row.median_test_worst_seat_rmse_db), "median_boost": _r(row.median_boost_db),
                "median_calls": _r(row.median_best_calls, 1),
            } for row in summary.itertuples()
        }

    if (results / "sensitivity/summary.csv").exists():
        summary = pd.read_csv(results / "sensitivity/summary.csv")
        key["sensitivity"] = {
            f"{row.perturbation}={row.level:g}/{row.method}": {
                "eq_change_rms": _r(row.median_eq_change_rms_db), "test_pooled_change": _r(row.median_test_pooled_change_db, 4),
                "test_worst_change": _r(row.median_test_worst_change_db, 4),
            } for row in summary.itertuples() if row.perturbation != "none"
        }

    if (results / "weighting/summary.csv").exists():
        summary = pd.read_csv(results / "weighting/summary.csv")
        key["weighting_median_test_pooled"] = {
            f"{row.method}/fit={row.fit_weighting}/score={row.score_weighting}": _r(row.median_test_pooled_rmse_db)
            for row in summary.itertuples()
        }

    if (results / "wideband/summary.csv").exists():
        summary = pd.read_csv(results / "wideband/summary.csv")
        key["wideband"] = {
            f"{row.condition}/K={row.filter_count}/n={row.train_count}/{row.method}": {
                "test_pooled": _r(row.median_test_pooled_rmse_db), "test_worst": _r(row.median_test_worst_seat_rmse_db),
                "median_boost": _r(row.median_boost_db),
            } for row in summary.itertuples()
        }

    if (results / "audio/manifest.json").exists():
        audio = json.loads((results / "audio/manifest.json").read_text(encoding="utf-8"))
        key["audio"] = {name: {"id": seat["receiver_id"], "no_eq": _r(seat["rmse_no_eq_db"]),
                               "mean_eq": _r(seat["rmse_mean_eq_db"])} for name, seat in audio["seats"].items()}
    key["generated_on"] = {"platform": platform.platform(), "machine": platform.machine(),
                           "python": platform.python_version()}
    return key


def markdown(key):
    lines = ["# Key results", "",
             "Generated by `python -m room_eq.digest` from the tables under `results/`.",
             f"Platform: {key['generated_on']['platform']} ({key['generated_on']['machine']}), "
             f"Python {key['generated_on']['python']}.", ""]
    for section, values in key.items():
        if section == "generated_on":
            continue
        lines += [f"## {section.replace('_', ' ')}", ""]
        if isinstance(values, dict) and values and all(isinstance(v, dict) for v in values.values()):
            columns = list(dict.fromkeys(c for v in values.values() for c in v))
            lines += ["| case | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
            for name, row in values.items():
                lines.append(f"| {name} | " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
        elif isinstance(values, dict):
            lines += [f"- {name}: {value}" for name, value in values.items()]
        else:
            lines.append(str(values))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    key = collect(args.results)
    (args.results / "key_results.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    (args.results / "KEY_RESULTS.md").write_text(markdown(key), encoding="utf-8")
    print(f"Wrote {args.results / 'key_results.json'} and {args.results / 'KEY_RESULTS.md'}")


if __name__ == "__main__":
    main()
