"""Shared loading, fitting and scoring helpers for the extended studies."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from room_eq.data import MD5, RECORD, SAMPLE_RATE, MeshRIR
from room_eq.initialization import filter_setup, seeded_starts
from room_eq.objectives import SeatObjective
from room_eq.preprocess import fractional_octave_spectra, log_spectra
from room_eq.smoke import middle_plane
from room_eq.solvers import lbfgsb, projected_gradient_norm


def load_configs(path=Path("configs/extended.yaml")):
    """Return the merged fitting configuration and the extended settings."""
    path = Path(path)
    extended = yaml.safe_load(path.read_text(encoding="utf-8"))
    main = yaml.safe_load(path.with_name(extended["main_config"]).read_text(encoding="utf-8"))
    smoke = yaml.safe_load(path.with_name(main["smoke_config"]).read_text(encoding="utf-8"))
    return {**smoke, **main}, extended


class Plane:
    """Spectra for every receiver on the middle MeshRIR plane."""

    def __init__(self, archive, config, *, band_hz=None, frequency_count=None, octave_fraction=None,
                 dataset=None):
        self.dataset = dataset or MeshRIR(archive)
        self.receivers = self.dataset.receivers
        self.ids, self.height = middle_plane(self.receivers)
        self.frequencies = np.geomspace(
            *(band_hz or config["band_hz"]), frequency_count or config["frequency_count"]
        )
        impulses = self.dataset.load(self.ids.tolist())
        arguments = (impulses, SAMPLE_RATE, self.frequencies, config["fft_length"], config["magnitude_floor"])
        if octave_fraction:
            spectra = fractional_octave_spectra(*arguments, octave_fraction)
        else:
            spectra = log_spectra(*arguments)
        self.spectra = dict(zip(self.ids.tolist(), spectra))

    def stack(self, ids):
        return np.stack([self.spectra[int(index)] for index in ids])

    def provenance(self, archive):
        return {
            "archive": str(archive), "dataset_record": RECORD, "release_md5": MD5,
            "sample_rate_hz": SAMPLE_RATE, "source_xyz_m": self.dataset.sources[0].tolist(),
            "plane_z_m": float(self.height),
        }


def frequency_weights(scheme, frequencies):
    """Normalized per-sample weights on a log-spaced grid.

    uniform: equal weight per log-frequency sample (equal weight per octave).
    erb: weight proportional to ERB-rate density, f / (1 + 0.00437 f) on a
         log grid, from E(f) = 21.4 log10(1 + 0.00437 f).
    linear: weight proportional to f, equal weight per Hz, which is what
         unweighted FFT bins would give.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    if scheme == "uniform":
        weights = np.ones_like(frequencies)
    elif scheme == "erb":
        weights = frequencies / (1 + 0.00437 * frequencies)
    elif scheme == "linear":
        weights = frequencies.copy()
    else:
        raise ValueError(f"Unknown weighting scheme {scheme}")
    return weights / weights.sum()


def weighted_metrics(responses, weights=None):
    """Seat and pooled RMSE metrics under per-frequency weights (sum one)."""
    responses = np.asarray(responses, dtype=float)
    if weights is None:
        weights = np.full(responses.shape[1], 1 / responses.shape[1])
    seat_rmse = np.sqrt(responses**2 @ weights)
    return {
        "mean_seat_rmse_db": float(seat_rmse.mean()),
        "pooled_rmse_db": float(np.sqrt(np.mean(responses**2 @ weights))),
        "worst_seat_rmse_db": float(seat_rmse.max()),
        "p95_seat_rmse_db": float(np.quantile(seat_rmse, 0.95)),
        "max_abs_deviation_db": float(np.abs(responses).max()),
    }


def make_objective(responses, frequencies, config, alpha, weights=None, temperature=None):
    return SeatObjective(
        responses, frequencies, SAMPLE_RATE, config["gain_regularization"], alpha,
        temperature if temperature is not None else config["temperature_db_squared"], weights,
    )


def fit_best(objective, starts, config, solver=lbfgsb):
    """Run ``solver`` from every start and return the lowest-objective fit."""
    lower, upper, _ = filter_setup(config)
    fits = []
    for name, initial in starts:
        began = perf_counter()
        fit = solver(
            objective, initial, lower, upper, budget=config["evaluation_budget"],
            tolerance=config["projected_gradient_tolerance"],
        )
        norm = projected_gradient_norm(fit.x, fit.jac, lower, upper)
        fits.append({
            "start": name, "parameters": np.asarray(fit.x), "objective": float(fit.fun),
            "projected_gradient": norm, "stationary": bool(norm <= config["projected_gradient_tolerance"]),
            "nfev": int(fit.nfev), "seconds": perf_counter() - began,
        })
    best = dict(min(fits, key=lambda row: row["objective"]))
    best["all_stationary"] = all(row["stationary"] for row in fits)
    best["total_nfev"] = sum(row["nfev"] for row in fits)
    return best


def standard_starts(config, count=None):
    starts = list(seeded_starts(config))
    return starts if count is None else starts[:count]


def dense_boost(parameters):
    from room_eq.biquad import response_db

    dense_hz = np.geomspace(1, SAMPLE_RATE / 2, 8192)
    return float(response_db(parameters, dense_hz, SAMPLE_RATE).max())


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, default=_json_default) + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def cluster_bootstrap_median(frame, value, cluster_columns, draws, seed):
    """95% interval for the median of ``value`` resampling whole clusters.

    Clusters (for example one training seed within one orientation) are
    drawn with replacement, keeping every row in a drawn cluster together.
    """
    groups = [group[value].to_numpy() for _, group in frame.groupby(cluster_columns)]
    rng = np.random.default_rng(seed)
    medians = np.empty(draws)
    for draw in range(draws):
        chosen = rng.integers(len(groups), size=len(groups))
        medians[draw] = np.median(np.concatenate([groups[index] for index in chosen]))
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))
