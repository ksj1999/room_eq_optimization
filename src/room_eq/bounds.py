"""Lower bounds from an unrestricted per-frequency shared correction.

Replacing the biquad cascade by an arbitrary shared dB correction u_j and
dropping the gain penalty can only lower each objective, so the minima here
bound every bounded, regularized parametric fit on the same seats:

* mean floor: min_u mean_m e_m(u) = 0.5 * sum_j w_j Var_m(h_mj), closed form.
* smooth floor: min_u F_{alpha,tau}(u), a smooth convex problem.
* exact floor: min_u alpha*mean_m e_m(u) + (1-alpha)*max_m e_m(u), the
  convex mean/max objective, bracketed by smooth minima at decreasing tau.
* worst-seat floor: the exact floor at alpha = 0, the smallest achievable
  worst-seat loss for any shared correction.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _seat_losses(responses, weights, u):
    residuals = responses + u
    return 0.5 * (residuals**2 @ weights), residuals * weights


def mean_floor(responses, weights):
    return 0.5 * float(weights @ responses.var(axis=0))


def _smooth_objective(responses, weights, alpha, temperature):
    count = len(responses)

    def objective(u):
        losses, seat_gradients = _seat_losses(responses, weights, u)
        scaled = losses / temperature
        normalization = logsumexp(scaled)
        probabilities = np.exp(scaled - normalization)
        value = alpha * losses.mean() + (1 - alpha) * temperature * (normalization - np.log(count))
        q = alpha / count + (1 - alpha) * probabilities
        return value, q @ seat_gradients

    return objective


def smooth_floor(responses, weights, alpha, temperature, start=None):
    """Minimize the unregularized smooth objective over unrestricted u (convex)."""
    start = -responses.mean(axis=0) if start is None else start
    fit = minimize(
        _smooth_objective(responses, weights, alpha, temperature), start, jac=True,
        method="L-BFGS-B",
        options={"maxiter": 50000, "maxfun": 100000, "gtol": 1e-12, "ftol": 1e-16},
    )
    return float(fit.fun), fit


def exact_floor(responses, weights, alpha, final_temperature=1e-4):
    """Bracket min_u alpha*mean(e) + (1-alpha)*max(e) over unrestricted u.

    Since tau*log(mean(exp(e/tau))) <= max(e), the smooth minimum at any tau
    is a certified lower bound. Decreasing tau geometrically (warm-started)
    tightens it, and the exact objective at the final minimizer is an
    attained upper value. The two differ by at most (1-alpha)*tau*log(M)
    plus optimization error; both are returned.
    """
    u = -responses.mean(axis=0)
    temperature = max(1.0, float(np.ptp(_seat_losses(responses, weights, u)[0])))
    lower = -np.inf
    while True:
        value, fit = smooth_floor(responses, weights, alpha, temperature, start=u)
        u = fit.x
        lower = max(lower, value)
        if temperature <= final_temperature:
            break
        temperature = max(final_temperature, temperature / 10)
    losses, _ = _seat_losses(responses, weights, u)
    attained = float(alpha * losses.mean() + (1 - alpha) * losses.max())
    return {"lower": float(lower), "attained": attained, "correction": u}


def unrestricted_bounds(responses, weights=None, alpha=0.5, temperature=2.0):
    """Return all floors for one set of training responses (dB re target)."""
    responses = np.asarray(responses, dtype=float)
    if weights is None:
        weights = np.full(responses.shape[1], 1 / responses.shape[1])
    mean_loss = mean_floor(responses, weights)
    smooth, _ = smooth_floor(responses, weights, alpha, temperature)
    exact = exact_floor(responses, weights, alpha)
    worst = exact_floor(responses, weights, 0.0)
    return {
        "mean_loss_floor": mean_loss,
        "pooled_rmse_floor_db": float(np.sqrt(2 * mean_loss)),
        "smooth_objective_floor": smooth,
        "exact_objective_floor": exact["lower"],
        "exact_objective_attained": exact["attained"],
        "worst_seat_loss_floor": worst["lower"],
        "worst_seat_loss_attained": worst["attained"],
        "worst_seat_rmse_floor_db": float(np.sqrt(2 * max(worst["lower"], 0))),
    }
