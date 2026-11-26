"""Mean and smooth worst-seat objectives for shared room equalization."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from room_eq.biquad import response_and_jacobian


@dataclass(frozen=True)
class SeatObjective:
    """Responses are in dB relative to the common target."""

    responses: np.ndarray
    frequencies: np.ndarray
    sample_rate: float
    regularization: float
    alpha: float = 1.0
    temperature: float = 1.0
    weights: np.ndarray | None = None

    def __post_init__(self):
        if not 0 <= self.alpha <= 1 or not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Expected alpha in [0, 1] and a positive finite temperature")
        if not np.isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("Expected finite nonnegative gain regularization")
        if self.weights is not None:
            weights = np.asarray(self.weights, dtype=float)
            if (weights.shape != np.shape(self.frequencies) or np.any(weights <= 0)
                    or not np.isclose(weights.sum(), 1)):
                raise ValueError("Expected positive frequency weights that sum to one")

    @property
    def frequency_weights(self):
        """Per-frequency weights w_j with sum one (uniform unless given)."""
        if self.weights is None:
            return np.full(len(self.frequencies), 1 / len(self.frequencies))
        return np.asarray(self.weights, dtype=float)

    def residuals(self, parameters):
        """Stacked residual vector r with mean loss 0.5*||r||^2 (alpha = 1 only).

        Rows are sqrt(w_j / M) * (h_mj + u_j) for every seat, followed by
        sqrt(lambda) * g_k for the gain penalty.
        """
        if self.alpha != 1:
            raise ValueError("The residual form represents the mean objective only")
        eq, jacobian = response_and_jacobian(parameters, self.frequencies, self.sample_rate)
        scale = np.sqrt(self.frequency_weights / len(self.responses))
        seats = len(self.responses)
        values = np.concatenate((
            ((self.responses + eq) * scale).ravel(),
            np.sqrt(self.regularization) * np.asarray(parameters)[::3],
        ))
        penalty = np.zeros((len(parameters) // 3, len(parameters)))
        penalty[np.arange(len(penalty)), np.arange(0, len(parameters), 3)] = np.sqrt(self.regularization)
        rows = np.vstack((np.tile(scale[:, None] * jacobian, (seats, 1)), penalty))
        return values, rows

    def evaluate(self, parameters, curvature=False):
        eq, jacobian = response_and_jacobian(parameters, self.frequencies, self.sample_rate)
        residuals = self.responses + eq
        if self.weights is None:
            # Uniform weights keep the original arithmetic bit for bit.
            weight = 1 / len(self.frequencies)
            losses = 0.5 * weight * np.sum(residuals**2, axis=1)
            seat_gradients = weight * (residuals @ jacobian)
        else:
            weight = self.frequency_weights
            losses = 0.5 * (residuals**2 @ weight)
            seat_gradients = (residuals * weight) @ jacobian
        value = float(losses.mean())
        gradient = seat_gradients.mean(axis=0)
        if self.alpha < 1:
            maximum = losses.max()
            with np.errstate(over="ignore"):
                scaled = (losses - maximum) / self.temperature
            normalization = logsumexp(scaled)
            probabilities = np.exp(scaled - normalization)
            # Use log1p when every scaled loss is close to zero so very large
            # temperatures do not round the normalized log mean to zero.
            log_mean = (
                np.log1p(np.expm1(scaled).mean())
                if scaled.min() > -0.5 else normalization - np.log(len(losses))
            )
            smooth_max = maximum + self.temperature * log_mean
            weighted_gradient = probabilities @ seat_gradients
            value = self.alpha * value + (1 - self.alpha) * smooth_max
            gradient = self.alpha * gradient + (1 - self.alpha) * weighted_gradient
        gains = parameters[::3]
        value += 0.5 * self.regularization * (gains @ gains)
        gradient[::3] += self.regularization * gains
        if not curvature:
            return value, gradient
        if self.weights is None:
            hessian = weight * (jacobian.T @ jacobian)
        else:
            hessian = jacobian.T @ (weight[:, None] * jacobian)
        gain_indices = np.arange(0, len(parameters), 3)
        hessian[gain_indices, gain_indices] += self.regularization
        if self.alpha < 1:
            centered = np.sqrt(probabilities[:, None]) * (seat_gradients - weighted_gradient)
            hessian += (1 - self.alpha) * (centered.T @ centered) / self.temperature
        return value, gradient, hessian
