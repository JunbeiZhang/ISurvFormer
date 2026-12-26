"""Landmark discrimination and calibration on common, fixed horizons."""

import numpy as np
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator


def concordance(risk_set, risk):
    duration = risk_set.duration.numpy()
    event = risk_set.event.numpy()
    if len(duration) < 2 or not event.any():
        return np.nan
    try:
        return float(concordance_index_censored(event, duration, risk)[0])
    except ValueError as exc:
        if "comparable" in str(exc).lower():
            return np.nan
        raise


def step_values(knots, values, times, initial):
    indexes = np.searchsorted(knots, times, side="right")
    return np.r_[initial, values][indexes]


def breslow_survival(fit, risk, target_risk, times):
    order = np.argsort(fit.duration.numpy())
    duration = fit.duration.numpy()[order]
    event = fit.event.numpy()[order]
    risk = np.asarray(risk, dtype=float)[order]
    knots, first = np.unique(duration, return_index=True)
    log_risk_set = np.logaddexp.accumulate(risk[::-1])[::-1][first]
    failures = np.add.reduceat(event.astype(float), first)
    # Center the log hazards to stabilize both the fit and inference.
    center = np.max(risk)
    observed = failures > 0
    log_increments = np.log(failures[observed]) + center - log_risk_set[observed]
    log_hazard = step_values(
        knots[observed], np.logaddexp.accumulate(log_increments), times, -np.inf
    )
    log_individual = np.asarray(target_risk)[:, None] - center + log_hazard
    return np.exp(-np.exp(np.minimum(log_individual, 700)))


def assess(fit, target, survival, risk):
    grid = target.grid
    duration = target.duration.numpy()
    event = target.event.numpy()
    result = {
        "n": len(target),
        "events_in_window": int((event & (duration <= grid[-1])).sum()),
        "cindex": np.nan,
        "ibs": np.nan,
        "ibs_ipcw": np.nan,
        "uno": np.nan,
        "iauc": np.nan,
    }
    if not len(target):
        return result
    if survival.shape != (len(target), len(grid)):
        raise ValueError("Incompatible survival predictions")
    if not np.isfinite(survival).all() or np.any(np.diff(survival, axis=1) > 1e-7):
        raise ValueError("Survival predictions must be finite and non-increasing")
    if np.any(survival < -1e-7) or np.any(survival > 1 + 1e-7):
        raise ValueError("Survival probabilities are out of bounds")
    result["cindex"] = concordance(target, risk)
    # Manuscript IBS over observable statuses. IPCW sensitivity estimate below.
    known = (duration[:, None] > grid) | event[:, None]
    sq = ((duration[:, None] > grid) - survival) ** 2
    if known.any(0).all():
        result["ibs"] = float(np.trapezoid((sq * known).sum(0) / known.sum(0), grid) / grid[-1])
    train_duration = fit.duration.numpy()
    if not len(fit) or grid[-1] > train_duration.max():
        return result
    knots, censor_survival = kaplan_meier_estimator(fit.event.numpy(), train_duration, reverse=True)
    censor_grid = step_values(knots, censor_survival, grid, 1.0)
    case = event[:, None] & (duration[:, None] <= grid)
    control = duration[:, None] > grid
    censor_at_event = step_values(knots, censor_survival, duration, 1.0)
    if np.any(censor_grid <= 0) or np.any(censor_at_event[case[:, -1]] <= 0):
        return result
    case_weight = np.divide(
        1.0, censor_at_event, out=np.zeros(len(target)), where=censor_at_event > 0
    )
    brier = (
        case * case_weight[:, None] * survival**2 + control * (1 - survival) ** 2 / censor_grid
    ).mean(axis=0)
    result["ibs_ipcw"] = float(np.trapezoid(brier, grid) / grid[-1])

    # Administrative censoring beyond the analysis window keeps all controls
    # and avoids extrapolating the training censoring distribution.
    from sksurv.util import Surv
    from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc

    if not case[:, -1].any() or not fit.event.any():
        return result
    train = Surv.from_arrays(fit.event.numpy(), train_duration)
    test = Surv.from_arrays(case[:, -1], np.minimum(duration, np.nextafter(grid[-1], np.inf)))
    try:
        result["uno"] = float(concordance_index_ipcw(train, test, risk)[0])
    except ValueError as exc:
        if "comparable" not in str(exc).lower():
            raise
    # Integrate cumulative/dynamic AUC using KM event mass at event times.
    knots = np.unique(duration[case[:, -1] & (duration < duration.max())])
    if len(knots):
        result["iauc"] = float(cumulative_dynamic_auc(train, test, risk, knots)[1])
    return result
