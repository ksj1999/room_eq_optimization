"""Extended solver study on the matched split: four methods, 50 starts, bounds.

Local solvers (generalized Gauss–Newton, L-BFGS-B, and bounded TRF least
squares for the mean loss) run from the same 51 starts: the near-flat start
and 50 seeded perturbations, the first four of which repeat the matched
benchmark. Differential evolution supplies a global baseline with and
without an L-BFGS-B polish. Unrestricted lower bounds give an optimality
reference for every objective value.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from room_eq.bounds import unrestricted_bounds
from room_eq.common import Plane, load_configs, make_objective, write_json, write_jsonl
from room_eq.data import ARCHIVE
from room_eq.initialization import filter_setup, seeded_starts
from room_eq.smoke import select_receivers
from room_eq.solvers import (
    differential_evolution_fit, generalized_gauss_newton, lbfgsb, projected_gradient_norm,
    trf_least_squares,
)

LOCAL_SOLVERS = {
    "generalized_gauss_newton": generalized_gauss_newton,
    "lbfgsb": lbfgsb,
    "trf_least_squares": trf_least_squares,
}


def calls_to_reach(history, target):
    """First evaluation index whose accepted objective is at most ``target``."""
    for row in history:
        if row["objective"] <= target:
            return int(row["evaluation"])
    return None


def best_of_k(values, calls, maximum_k, permutations, seed):
    """Expected best objective and cumulative calls for k random starts."""
    rng = np.random.default_rng(seed)
    values, calls = np.asarray(values), np.asarray(calls)
    rows = []
    orders = np.array([rng.permutation(len(values)) for _ in range(permutations)])
    for k in range(1, maximum_k + 1):
        chosen = orders[:, :k]
        rows.append({
            "k": k, "expected_best_objective": float(values[chosen].min(axis=1).mean()),
            "expected_calls": float(calls[chosen].sum(axis=1).mean()),
        })
    return rows


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["solver_study"]
    plane = Plane(archive, config)
    train, test, _ = select_receivers(plane.receivers, config["train_count"], config["test_count"], config["seed"])
    train_db, test_db = plane.stack(train), plane.stack(test)
    reference = float(train_db.mean())
    train_db, test_db = train_db - reference, test_db - reference
    frequencies = plane.frequencies
    lower, upper, _ = filter_setup(config)
    tolerance = config["projected_gradient_tolerance"]
    budget = config["evaluation_budget"]
    extra = [settings["extra_seed_offset"] + index for index in range(settings["extra_multistart_seeds"])]
    starts = list(seeded_starts({**config, "start_seeds": settings["multistart_seeds"] + extra}))
    objectives = {"mean": 1.0, "robust": config["primary_robust_alpha"]}

    runs = []
    for method, alpha in objectives.items():
        objective = make_objective(train_db, frequencies, config, alpha)
        for solver_name, solve in LOCAL_SOLVERS.items():
            if solver_name == "trf_least_squares" and alpha != 1:
                continue  # A least-squares solver cannot represent the log-sum-exp term.
            for index, (start, initial) in enumerate(starts):
                began = perf_counter()
                fit = solve(objective, initial, lower, upper, budget=budget, tolerance=tolerance)
                elapsed = perf_counter() - began
                norm = projected_gradient_norm(fit.x, fit.jac, lower, upper)
                final = float(fit.fun)
                runs.append({
                    "method": method, "alpha": alpha, "solver": solver_name, "start": start,
                    "start_index": index, "objective": final, "projected_gradient": norm,
                    "stationary": bool(norm <= tolerance), "message": str(fit.message),
                    "nfev": int(fit.nfev), "seconds": elapsed,
                    "calls_to_final_1e-6": calls_to_reach(fit.history, final + 1e-6 * abs(final)),
                    "parameters": fit.x.tolist(),
                    "history": fit.history if index < settings["history_starts"] else None,
                })
        for seed in settings["de_seeds"]:
            began = perf_counter()
            fit = differential_evolution_fit(
                objective, lower, upper, budget=settings["de_budget"], seed=seed,
                tolerance=tolerance, polish_budget=settings["de_polish_budget"],
            )
            elapsed = perf_counter() - began
            stages = fit.stages
            runs.append({
                "method": method, "alpha": alpha, "solver": "differential_evolution",
                "start": f"de_{seed}", "start_index": None,
                "objective": stages["global_objective"],
                "projected_gradient": stages["global_projected_gradient"],
                "stationary": bool(stages["global_projected_gradient"] <= tolerance),
                "message": stages["global_message"], "nfev": stages["global_evaluations"],
                "seconds": None, "calls_to_final_1e-6": None,
                "parameters": stages["global_x"],
                "history": [row for row in fit.history if row["evaluation"] <= stages["global_evaluations"]],
            })
            norm = projected_gradient_norm(fit.x, fit.jac, lower, upper)
            runs.append({
                "method": method, "alpha": alpha, "solver": "differential_evolution_polished",
                "start": f"de_{seed}", "start_index": None, "objective": float(fit.fun),
                "projected_gradient": norm, "stationary": bool(norm <= tolerance),
                "message": str(fit.message), "nfev": int(fit.nfev), "seconds": elapsed,
                "calls_to_final_1e-6": None, "parameters": np.asarray(fit.x).tolist(),
                "history": fit.history,
            })

    bounds = unrestricted_bounds(train_db, None, config["primary_robust_alpha"], config["temperature_db_squared"])
    frame = pd.DataFrame([{k: v for k, v in row.items() if k not in {"history", "parameters"}} for row in runs])
    best_known = frame.groupby("method")["objective"].min()
    floors = {"mean": bounds["mean_loss_floor"], "robust": bounds["smooth_objective_floor"]}
    frame["best_known"] = frame["method"].map(best_known)
    frame["floor"] = frame["method"].map(floors)
    frame["gap_to_best_known"] = frame["objective"] - frame["best_known"]
    frame["near_best_1pct"] = frame["gap_to_best_known"] <= 0.01 * frame["best_known"]

    summary = frame.groupby(["method", "solver"]).agg(
        runs=("objective", "size"), stationary_runs=("stationary", "sum"),
        best_objective=("objective", "min"), median_objective=("objective", "median"),
        q25_objective=("objective", lambda v: v.quantile(0.25)),
        q75_objective=("objective", lambda v: v.quantile(0.75)),
        near_best_fraction=("near_best_1pct", "mean"),
        distinct_endpoints_1e3=("objective", lambda v: int(np.unique(np.round(v, 3)).size)),
        median_calls=("nfev", "median"), median_calls_to_final=("calls_to_final_1e-6", "median"),
        median_seconds=("seconds", "median"),
    ).reset_index()
    summary["floor"] = summary["method"].map(floors)
    summary["best_gap_to_floor"] = summary["best_objective"] - summary["floor"]

    curves = []
    for (method, solver), group in frame[frame["start_index"].notna()].groupby(["method", "solver"]):
        for row in best_of_k(group["objective"], group["nfev"], 20, settings["best_of_k_permutations"], 5403):
            curves.append({"method": method, "solver": solver, **row})
    curves = pd.DataFrame(curves)

    # Acoustic scores of the best fit per solver and objective (training choice).
    from room_eq.biquad import response_db
    from room_eq.data import SAMPLE_RATE
    from room_eq.smoke import metrics

    scores = []
    for (method, solver), group in frame.groupby(["method", "solver"]):
        best = runs[group["objective"].idxmin()]
        eq = response_db(np.asarray(best["parameters"]), frequencies, SAMPLE_RATE)
        row = {"method": method, "solver": solver, "objective": best["objective"]}
        for name, data in (("train", train_db), ("test", test_db)):
            row.update({f"{name}_{key}": value for key, value in metrics(data + eq).items()})
        scores.append(row)

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {
        **plane.provenance(archive), "train_ids": train, "test_ids": test,
        "level_reference_db": reference, "config": config, "solver_study": settings,
        "bounds": bounds, "best_known": best_known.to_dict(),
    })
    write_jsonl(output / "runs.jsonl", runs)
    frame.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    curves.to_csv(output / "best_of_k.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "scores.csv", index=False)
    plot(output, frame, runs, curves, floors)
    print(f"Saved {len(runs)} solver runs to {output}")


def plot(output, frame, runs, curves, floors):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = {
        "generalized_gauss_newton": "Gauss–Newton", "lbfgsb": "L-BFGS-B",
        "trf_least_squares": "TRF least squares", "differential_evolution": "Diff. evolution",
        "differential_evolution_polished": "DE + polish",
    }
    colors = dict(zip(labels, ("#9b4b30", "#3d76a3", "#5b8c3a", "#7a5aa6", "#b08a2e")))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, method in zip(axes, ("mean", "robust")):
        subset = frame[frame["method"] == method]
        solvers = [name for name in labels if name in set(subset["solver"])]
        for position, solver in enumerate(solvers):
            values = subset[subset["solver"] == solver]["objective"].to_numpy()
            jitter = np.random.default_rng(position).uniform(-0.15, 0.15, values.size)
            ax.scatter(position + jitter, values, s=12, alpha=0.6, color=colors[solver])
            ax.hlines(np.median(values), position - 0.3, position + 0.3, color="0.1")
        ax.axhline(floors[method], color="0.4", linestyle="--", linewidth=1, label="Unrestricted floor")
        ax.set_xticks(range(len(solvers)), [labels[name] for name in solvers], rotation=20)
        ax.set(title=f"{method.capitalize()} objective", ylabel="Final objective (dB²)")
        ax.legend(loc="upper right")
    figure.savefig(output / "endpoints.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, method in zip(axes, ("mean", "robust")):
        for solver, group in curves[curves["method"] == method].groupby("solver"):
            ax.plot(group["expected_calls"], group["expected_best_objective"], "o-", markersize=3,
                    color=colors[solver], label=labels[solver])
        polished = frame[(frame["method"] == method) & (frame["solver"] == "differential_evolution_polished")]
        ax.scatter(polished["nfev"], polished["objective"], marker="*", s=60,
                   color=colors["differential_evolution_polished"], label="DE + polish (single run)")
        ax.set(xscale="log", title=f"{method.capitalize()} objective: multistart",
               xlabel="Expected cumulative calls (k = 1..20 starts)", ylabel="Expected best objective (dB²)")
        ax.legend()
    figure.savefig(output / "multistart.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, method in zip(axes, ("mean", "robust")):
        best = frame[frame["method"] == method]["objective"].min()
        shown = set()
        for row in runs:
            if row["method"] != method or not row["history"] or row["start_index"] not in (None, 0, 1, 2, 3, 4):
                continue
            history = row["history"]
            label = labels[row["solver"]] if row["solver"] not in shown else None
            shown.add(row["solver"])
            ax.semilogy([h["evaluation"] for h in history],
                        [max(h["objective"] - best, 1e-9) for h in history],
                        color=colors[row["solver"]], alpha=0.6, label=label)
        ax.set(xscale="log", title=method.capitalize(), xlabel="Objective evaluations",
               ylabel="Objective above best known")
        ax.legend(fontsize=8)
    figure.savefig(output / "convergence_all.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/solvers"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
