import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from room_eq.audio_demo import synthesize
from room_eq.biquad import response_and_jacobian
from room_eq.bounds import exact_floor, mean_floor, smooth_floor, unrestricted_bounds
from room_eq.common import cluster_bootstrap_median, frequency_weights, weighted_metrics
from room_eq.data import ARCHIVE
from room_eq.experiments import ORIENTATIONS, spatial_splits
from room_eq.objectives import SeatObjective
from room_eq.preprocess import fractional_octave_spectra
from room_eq.sensitivity import jittered_positions, sorted_parameter_change, training_region
from room_eq.smoke import metrics
from room_eq.solver_study import best_of_k, calls_to_reach
from room_eq.solvers import (
    differential_evolution_fit, generalized_gauss_newton, projected_gradient_norm, trf_least_squares,
)

FREQUENCIES = np.geomspace(50, 500, 80)
PARAMETERS = np.array([-7, np.log(80), np.log(3), 2, np.log(285), np.log(0.7)])
RESPONSES = np.random.default_rng(5403).normal(0, 4, size=(9, len(FREQUENCIES)))


def central_difference(function, x):
    steps = 1e-5 * np.eye(x.size)
    return np.stack([(function(x + h) - function(x - h)) / 2e-5 for h in steps], axis=-1)


def grid(spacing=0.05, half=0.5):
    axis = np.round(np.arange(-half, half + spacing / 2, spacing), 10)
    return np.array([(x, y, 0.0) for x in axis for y in axis])


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_weighted_objective_gradient_and_curvature(alpha):
    weights = frequency_weights("erb", FREQUENCIES)
    objective = SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, alpha, 2, weights)
    value, gradient, curvature = objective.evaluate(PARAMETERS, curvature=True)
    numerical = central_difference(lambda x: objective.evaluate(x)[0], PARAMETERS)
    np.testing.assert_allclose(gradient, numerical, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(curvature, curvature.T, atol=1e-12)
    assert np.linalg.eigvalsh(curvature).min() >= -1e-10


def test_explicit_uniform_weights_match_default():
    uniform = frequency_weights("uniform", FREQUENCIES)
    default = SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, 0.5, 2)
    explicit = SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, 0.5, 2, uniform)
    for left, right in zip(default.evaluate(PARAMETERS, True), explicit.evaluate(PARAMETERS, True)):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, weights=np.ones(len(FREQUENCIES)))


def test_residual_form_matches_mean_objective():
    weights = frequency_weights("linear", FREQUENCIES)
    objective = SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, 1.0, 2, weights)
    values, rows = objective.residuals(PARAMETERS)
    value, gradient = objective.evaluate(PARAMETERS)
    assert 0.5 * values @ values == pytest.approx(value, rel=1e-12)
    np.testing.assert_allclose(rows.T @ values, gradient, rtol=1e-10, atol=1e-12)
    numerical = central_difference(lambda x: objective.residuals(x)[0], PARAMETERS)
    np.testing.assert_allclose(rows, numerical, rtol=2e-6, atol=1e-7)
    with pytest.raises(ValueError):
        SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.01, 0.5, 2).residuals(PARAMETERS)


class BoxQuadratic:
    """0.5 * ||x - target||^2 with a residual form, minimized at the clipped target."""

    target = np.array([-2.0, 0.25, 2.0])

    def residuals(self, x):
        return x - self.target, np.eye(3)

    def evaluate(self, x, curvature=False):
        delta = x - self.target
        value = 0.5 * (delta @ delta)
        return (value, delta, np.eye(3)) if curvature else (value, delta)


def test_trf_least_squares_meets_shared_tolerance():
    lower, upper = -np.ones(3), np.ones(3)
    fit = trf_least_squares(BoxQuadratic(), np.zeros(3), lower, upper, budget=200, tolerance=1e-7)
    assert fit.success
    assert np.all((fit.x >= lower) & (fit.x <= upper))
    np.testing.assert_allclose(fit.x, [-1, 0.25, 1], atol=1e-6)
    assert np.all(np.diff([row["objective"] for row in fit.history]) <= 1e-15)


def test_differential_evolution_respects_bounds_and_budget():
    lower, upper = -np.ones(3), np.ones(3)
    fit = differential_evolution_fit(BoxQuadratic(), lower, upper, budget=3000, seed=1, tolerance=1e-7,
                                     polish_budget=200)
    assert fit.stages["global_evaluations"] <= 3000
    assert np.all((fit.x >= lower) & (fit.x <= upper))
    np.testing.assert_allclose(fit.x, [-1, 0.25, 1], atol=1e-6)
    assert fit.fun <= fit.stages["global_objective"]


def test_gauss_newton_stops_at_stationary_start():
    fit = generalized_gauss_newton(BoxQuadratic(), np.array([-1, 0.25, 1.0]), -np.ones(3), np.ones(3),
                                   budget=10, tolerance=1e-9)
    assert fit.success and fit.nfev == 1


def test_gauss_newton_reports_failed_line_search():
    class Misleading:
        """Reports a gradient whose descent directions increase the value."""

        def evaluate(self, x, curvature=False):
            value = float(np.sum(x**2))
            gradient = -2 * x - 1.0
            return (value, gradient, np.eye(len(x))) if curvature else (value, gradient)

    start = np.array([0.5, -0.5])
    fit = generalized_gauss_newton(Misleading(), start, -np.ones(2) * 5, np.ones(2) * 5, budget=200, tolerance=1e-9)
    assert not fit.success
    assert fit.message == "line search could not find sufficient decrease"
    np.testing.assert_array_equal(fit.x, start)


def test_unrestricted_bounds():
    weights = np.full(RESPONSES.shape[1], 1 / RESPONSES.shape[1])
    assert mean_floor(RESPONSES, weights) == pytest.approx(0.5 * np.mean(RESPONSES.var(axis=0)))
    bounds = unrestricted_bounds(RESPONSES, weights, 0.5, 2.0)
    assert bounds["mean_loss_floor"] <= bounds["smooth_objective_floor"] <= bounds["exact_objective_floor"] + 1e-9
    assert bounds["exact_objective_floor"] <= bounds["exact_objective_attained"] + 1e-12
    assert bounds["worst_seat_loss_attained"] - bounds["worst_seat_loss_floor"] < 1e-3
    zero_correction = 0.5 * (RESPONSES**2 @ weights)
    assert bounds["worst_seat_loss_floor"] <= (0.5 * ((RESPONSES - RESPONSES.mean(axis=0)) ** 2 @ weights)).max()
    assert bounds["worst_seat_loss_floor"] <= zero_correction.max()
    # Any parametric correction is an unrestricted correction, so its smooth
    # objective (without the nonnegative gain penalty) cannot beat the floor.
    objective = SeatObjective(RESPONSES, FREQUENCIES, 48000, 0.0, 0.5, 2.0)
    assert objective.evaluate(PARAMETERS)[0] >= bounds["smooth_objective_floor"] - 1e-9


def test_worst_seat_floor_known_cases():
    weights = np.full(4, 0.25)
    single = exact_floor(np.array([[3.0, -1.0, 2.0, 0.5]]), weights, 0.0)
    assert single["attained"] == pytest.approx(0, abs=1e-8)
    symmetric = np.array([[2.0] * 4, [-2.0] * 4])
    result = exact_floor(symmetric, weights, 0.0)
    assert result["lower"] == pytest.approx(2.0, abs=1e-3)
    assert result["attained"] == pytest.approx(2.0, abs=1e-6)
    value, _ = smooth_floor(symmetric, weights, 1.0, 1.0)
    assert value == pytest.approx(2.0, abs=1e-9)


@pytest.mark.parametrize("orientation", list(ORIENTATIONS))
def test_rotated_splits_are_disjoint_and_separated(orientation):
    receivers = grid()
    config = {"seed": 5403, "spatial_seeds": [101, 202], "training_counts": [3, 10],
              "min_test_x_m": 0.25, "max_training_x_m": 0}
    axis, sign = ORIENTATIONS[orientation]
    splits = list(spatial_splits(receivers, config, orientation))
    for _, train, test in splits:
        assert len(test) == 126 and set(train).isdisjoint(test)
        np.testing.assert_allclose(receivers[train[0], :2], 0)
        gap = np.min(sign * receivers[test, axis]) - np.max(sign * receivers[train, axis])
        assert gap >= 0.25 - 1e-12
    np.testing.assert_array_equal(splits[0][1], splits[1][1][:3])


def test_original_orientation_is_unchanged():
    receivers = grid()
    config = {"seed": 5403, "spatial_seeds": [101], "training_counts": [5],
              "min_test_x_m": 0.25, "max_training_x_m": 0}
    default = list(spatial_splits(receivers, config))
    explicit = list(spatial_splits(receivers, config, "+x"))
    for (_, a, b), (_, c, d) in zip(default, explicit):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_fractional_octave_smoothing_of_impulse_is_flat():
    impulse = np.zeros((2, 4096))
    impulse[0, 10] = 1
    impulse[1, 0] = 0.5
    frequencies = np.geomspace(50, 16000, 64)
    smoothed = fractional_octave_spectra(impulse, 48000, frequencies, 8192, 1e-12, 6)
    np.testing.assert_allclose(smoothed[0], 0, atol=1e-9)
    np.testing.assert_allclose(smoothed[1], 20 * np.log10(0.5), atol=1e-9)


def test_jitter_moves_by_requested_distance_inside_region():
    receivers = grid()
    plane = np.arange(len(receivers))
    config = {"max_training_x_m": 0}
    region = training_region(receivers, plane, config, "+x")
    train = np.array([220, 200, 10])
    moved = jittered_positions(receivers, plane, train, region, 0.05, np.random.default_rng(0))
    distances = np.linalg.norm(receivers[moved, :2] - receivers[train, :2], axis=1)
    np.testing.assert_allclose(distances, 0.05, atol=1e-9)
    assert np.all(receivers[moved, 0] <= 0)
    assert len(set(moved)) == len(moved)


def test_sorted_parameter_change_ignores_filter_order():
    swapped = PARAMETERS.reshape(-1, 3)[::-1].ravel()
    change = sorted_parameter_change(swapped, PARAMETERS)
    assert change["median_gain_change_db"] == 0 and change["median_center_change_octaves"] == 0


def test_frequency_weights_and_weighted_metrics():
    for scheme in ("uniform", "erb", "linear"):
        weights = frequency_weights(scheme, FREQUENCIES)
        assert weights.sum() == pytest.approx(1) and np.all(weights > 0)
    assert np.all(np.diff(frequency_weights("erb", FREQUENCIES)) > 0)
    reference = metrics(RESPONSES)
    for key, value in weighted_metrics(RESPONSES).items():
        assert value == pytest.approx(reference[key], rel=1e-12)


def test_cluster_bootstrap_and_best_of_k():
    frame = pd.DataFrame({"cluster": np.repeat([0, 1, 2], 4), "value": 1.5})
    assert cluster_bootstrap_median(frame, "value", ["cluster"], 50, 0) == (1.5, 1.5)
    curve = best_of_k([3.0, 1.0, 2.0], [10, 20, 30], 3, 200, 0)
    assert curve[-1]["expected_best_objective"] == 1.0
    assert curve[-1]["expected_calls"] == 60
    history = [{"evaluation": 1, "objective": 5}, {"evaluation": 9, "objective": 2}]
    assert calls_to_reach(history, 2.5) == 9 and calls_to_reach(history, 1) is None


def test_synthesized_signal_is_deterministic_and_bounded():
    first = synthesize(1.0, 8000, 3)
    np.testing.assert_array_equal(first, synthesize(1.0, 8000, 3))
    assert np.max(np.abs(first)) == pytest.approx(1)


requires_data = pytest.mark.skipif(not ARCHIVE.is_file(), reason="MeshRIR archive is not installed")


@requires_data
@pytest.mark.parametrize("path", ["results/main/manifest.json", "results/spatial_cv/manifest.json"])
def test_published_splits_have_no_leakage(path):
    from room_eq.data import MeshRIR

    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    receivers = MeshRIR(ARCHIVE).receivers
    for split in manifest["splits"]:
        train, test = np.array(split["train_ids"]), np.array(split["test_ids"])
        assert set(train).isdisjoint(test)
        if split.get("study") == "matched":
            continue
        axis, sign = ORIENTATIONS[split.get("orientation", "+x")]
        gap = np.min(sign * receivers[test, axis]) - np.max(sign * receivers[train, axis])
        assert gap >= 0.25 - 1e-9


@requires_data
def test_published_spatial_scores_recompute_from_saved_filters():
    from room_eq.biquad import response_db
    from room_eq.common import Plane, load_configs

    config, _ = load_configs()
    plane = Plane(ARCHIVE, config)
    manifest = json.loads(Path("results/main/manifest.json").read_text(encoding="utf-8"))
    scores = pd.read_csv("results/main/scores.csv")
    runs = [json.loads(line) for line in Path("results/main/runs.jsonl").read_text(encoding="utf-8").splitlines()]
    split = next(s for s in manifest["splits"] if s["study"] == "spatial" and len(s["train_ids"]) == 20)
    anchor = manifest["spatial_reference_receiver"]
    test = plane.stack(split["test_ids"]) - plane.spectra[anchor].mean()
    fit = min((r for r in runs if r["study"] == "spatial" and r["seed"] == split["seed"]
               and r["train_count"] == 20 and r["method"] == "mean"), key=lambda r: r["objective"])
    eq = response_db(np.array(fit["parameters"]), plane.frequencies, 48000)
    row = scores[(scores["study"] == "spatial") & (scores["seed"] == split["seed"])
                 & (scores["train_count"] == 20) & (scores["method"] == "mean")].iloc[0]
    recomputed = metrics(test + eq)
    assert recomputed["pooled_rmse_db"] == pytest.approx(row["test_pooled_rmse_db"], abs=1e-9)
    assert recomputed["worst_seat_rmse_db"] == pytest.approx(row["test_worst_seat_rmse_db"], abs=1e-9)
