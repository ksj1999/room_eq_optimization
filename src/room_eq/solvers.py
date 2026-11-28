"""Matched solvers for the shared-EQ objectives.

Local methods: projected damped generalized Gauss–Newton (custom), SciPy
L-BFGS-B, and SciPy's bounded trust-region reflective least squares (mean
loss only). Global baseline: SciPy differential evolution with an optional
L-BFGS-B polish. Every solver returns an OptimizeResult with ``history``
rows holding the evaluation index and objective.
"""

import numpy as np
from scipy.optimize import OptimizeResult, differential_evolution, least_squares, minimize


def projected_gradient_norm(x, gradient, lower, upper):
    return float(np.linalg.norm(x - np.clip(x - gradient, lower, upper), ord=np.inf))


def lbfgsb(objective, initial, lower, upper, *, budget, tolerance):
    history = []
    evaluations = 0
    gradient = None

    def evaluate(x):
        nonlocal evaluations, gradient
        evaluations += 1
        value, gradient = objective.evaluate(x)
        if evaluations == 1:
            record(x, value)
        return value, gradient

    def record(x, value):
        history.append({
            "evaluation": evaluations, "objective": float(value),
            "projected_gradient": projected_gradient_norm(x, gradient, lower, upper),
        })

    def callback(intermediate_result):
        record(intermediate_result.x, intermediate_result.fun)

    result = minimize(
        evaluate, initial, jac=True, method="L-BFGS-B",
        bounds=list(zip(lower, upper)), callback=callback,
        options={"maxfun": budget, "maxiter": budget, "gtol": tolerance, "ftol": 1e-13},
    )
    result.history = history
    return result


def generalized_gauss_newton(objective, initial, lower, upper, *, budget, tolerance):
    """Fit with projected damped steps and a scaled gradient fallback."""
    x = np.clip(initial, lower, upper)
    value, gradient, hessian = objective.evaluate(x, curvature=True)
    evaluations = hessian_evaluations = 1
    damping = 1e-3
    history = []
    status = "evaluation budget reached"
    step_kind = "initial"
    while True:
        norm = projected_gradient_norm(x, gradient, lower, upper)
        history.append({
            "evaluation": evaluations, "objective": value,
            "projected_gradient": norm, "damping": damping, "step": step_kind,
        })
        if norm <= tolerance:
            status = "projected gradient tolerance reached"
            break
        if evaluations >= budget:
            break
        diagonal = np.maximum(hessian.diagonal(), 1e-3)
        free = ~(((x == lower) & (gradient > 0)) | ((x == upper) & (gradient < 0)))
        direction = np.zeros_like(x)
        indices = np.flatnonzero(free)
        block = hessian[np.ix_(indices, indices)] + damping * np.diag(diagonal[indices])
        direction[indices] = np.linalg.solve(block, -gradient[indices])
        alternatives = (
            ("gauss_newton", direction),
            ("projected_gradient", -gradient / diagonal),
        )
        accepted = False
        for step_kind, direction in alternatives:
            for backtrack in range(18):
                candidate = np.clip(x + 0.5**backtrack * direction, lower, upper)
                slope = gradient @ (candidate - x)
                if slope >= 0:
                    continue
                if evaluations >= budget:
                    break
                trial = objective.evaluate(candidate, curvature=True)
                evaluations += 1
                hessian_evaluations += 1
                if trial[0] < value and trial[0] <= value + 1e-4 * slope:
                    x = candidate
                    value, gradient, hessian = trial
                    if step_kind == "gauss_newton" and backtrack == 0:
                        damping = max(1e-8, damping * 0.4)
                    else:
                        damping = min(1e8, damping * 4)
                    accepted = True
                    break
            if accepted or evaluations >= budget:
                break
        if not accepted:
            if evaluations < budget:
                status = "line search could not find sufficient decrease"
            break
    return OptimizeResult(
        x=x, fun=value, jac=gradient, nfev=evaluations, njev=evaluations,
        nhev=hessian_evaluations, nit=len(history) - 1, history=history,
        success=norm <= tolerance, message=status,
    )


def trf_least_squares(objective, initial, lower, upper, *, budget, tolerance):
    """Bounded trust-region reflective least squares on the mean objective.

    This is the bounded counterpart of Levenberg–Marquardt (SciPy's ``lm``
    does not accept bounds). TRF's own gradient test scales components near
    a bound, so it is disabled and the fit stops on the shared projected-
    gradient criterion, checked at every accepted iterate, or at the budget.
    Each residual call computes the residual and its Jacobian together, so a
    Jacobian request at a new point counts as an extra evaluation. The
    history records accepted iterates.
    """
    history = []
    evaluations = 0
    cache = {}

    def residual(x):
        nonlocal evaluations
        evaluations += 1
        values, rows = objective.residuals(x)
        cache["x"], cache["values"], cache["rows"] = x.copy(), values, rows
        if not history:
            record(x, values, rows)
        return values

    def jacobian(x):
        nonlocal evaluations
        if "x" in cache and np.array_equal(cache["x"], x):
            return cache["rows"]
        evaluations += 1
        return objective.residuals(x)[1]

    def record(x, values, rows):
        norm = projected_gradient_norm(x, rows.T @ values, lower, upper)
        history.append({
            "evaluation": evaluations, "objective": 0.5 * float(values @ values),
            "projected_gradient": norm,
        })
        return norm

    def callback(intermediate_result):
        x = intermediate_result.x
        if "x" in cache and np.array_equal(cache["x"], x):
            values, rows = cache["values"], cache["rows"]
        else:
            values, rows = objective.residuals(x)
        if record(x, values, rows) <= tolerance:
            raise StopIteration

    fit = least_squares(
        residual, np.clip(initial, lower, upper), jac=jacobian, bounds=(lower, upper),
        method="trf", ftol=None, xtol=None, gtol=1e-15, max_nfev=budget, x_scale=1.0,
        callback=callback,
    )
    value, gradient = objective.evaluate(fit.x)
    norm = projected_gradient_norm(fit.x, gradient, lower, upper)
    return OptimizeResult(
        x=fit.x, fun=value, jac=gradient, nfev=evaluations, njev=fit.njev,
        nit=len(history) - 1, history=history, success=norm <= tolerance,
        message="projected gradient tolerance reached" if norm <= tolerance else str(fit.message),
        status=fit.status,
    )


def differential_evolution_fit(objective, lower, upper, *, budget, seed, tolerance, polish_budget=0):
    """Global search with SciPy differential evolution, optionally polished.

    Differential evolution uses objective values only. With ``polish_budget``
    positive, L-BFGS-B starts from the best member and its calls are added
    to the count. The returned ``stages`` give the unpolished result.
    """
    history = []
    evaluations = 0
    best = np.inf
    dimension = len(lower)
    population = 15

    def value_only(x):
        nonlocal evaluations, best
        evaluations += 1
        value = objective.evaluate(x)[0]
        if value < best:
            best = value
            history.append({"evaluation": evaluations, "objective": float(value)})
        return value

    generations = max(1, budget // (population * dimension) - 1)
    search = differential_evolution(
        value_only, list(zip(lower, upper)), popsize=population, maxiter=generations,
        seed=seed, polish=False, init="latinhypercube", updating="immediate",
    )
    global_value, global_gradient = objective.evaluate(search.x)
    stages = {
        "global_x": search.x.tolist(), "global_objective": float(global_value),
        "global_evaluations": evaluations, "global_message": str(search.message),
        "global_projected_gradient": projected_gradient_norm(search.x, global_gradient, lower, upper),
    }
    x, value, gradient = search.x, global_value, global_gradient
    if polish_budget > 0:
        polish = lbfgsb(objective, search.x, lower, upper, budget=polish_budget, tolerance=tolerance)
        offset = evaluations
        history.extend(
            {**row, "evaluation": offset + row["evaluation"]}
            for row in polish.history if row["objective"] < best
        )
        evaluations += polish.nfev
        x, value, gradient = polish.x, float(polish.fun), polish.jac
    norm = projected_gradient_norm(x, gradient, lower, upper)
    return OptimizeResult(
        x=x, fun=value, jac=gradient, nfev=evaluations, njev=evaluations - stages["global_evaluations"],
        nit=search.nit, history=history, success=norm <= tolerance,
        message=str(search.message), stages=stages,
    )
