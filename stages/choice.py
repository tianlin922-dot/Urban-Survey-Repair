"""Availability-aware multinomial logit and common feature encoding."""
from numerics import COLUMNS, ONE, ROWS, ZERO
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from stages.borrowing import availability
from surveys import utility_terms


def design(survey, frame):
    terms = utility_terms(survey, frame)
    blocks = [np.column_stack([np.broadcast_to(v, len(frame)) for v in terms[key]])
              for key in survey["mnl"]]
    x = np.stack(blocks, axis=-ONE).astype(float)
    mask = availability(frame, survey).to_numpy()
    x[~mask] = ZERO
    if not mask.any(axis=COLUMNS).all() or not np.isfinite(x).all():
        raise ValueError("Check availability and the coding of the utility fields.")
    return x, mask


def indicators(survey, frame):
    y = frame[survey["choice"]].to_numpy()
    return (y[:, None] == list(survey["options"])).astype(float)


def probabilities(x, mask, beta):
    return softmax(np.where(mask, x @ beta, -np.inf), axis=COLUMNS)


def fit_mnl(survey, frame, weights=None):
    """Maximise weighted conditional log likelihood. Return coefficients in source units."""
    x, mask = design(survey, frame)
    y = indicators(survey, frame)
    if not (y * mask).sum(axis=COLUMNS).all():
        raise ValueError("Fit on valid observed choices.")
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    scale = np.sqrt(np.mean(np.square(x), axis=(ROWS, COLUMNS)))
    scale[scale == ZERO] = ONE
    x /= scale

    def loss(beta):
        u = x @ beta
        feasible = np.where(mask, u, -np.inf)
        nll = logsumexp(feasible, axis=COLUMNS) - (u * y).sum(axis=COLUMNS)
        gradient = np.einsum("i,ij,ijk->k", w, softmax(feasible, axis=COLUMNS) - y, x)
        return w @ nll, gradient

    result = minimize(loss, np.zeros(len(scale)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return pd.Series(result.x / scale, index=survey["mnl"], name="coefficient")


def features(survey, train, test):
    """Fit categorical support and imputation on training tasks only."""
    excluded = [survey["choice"], "ID", "id"]
    left = pd.get_dummies(train.drop(columns=excluded, errors="ignore"), dtype=float)
    right = pd.get_dummies(test.drop(columns=excluded, errors="ignore"), dtype=float)
    fill = left.median().fillna(ZERO)
    return left.fillna(fill).to_numpy(float), right.reindex(columns=left.columns, fill_value=ZERO).fillna(fill).to_numpy(float)


def ordered_scores(model, x, modes, mask):
    """Put scores in survey order, including models that expose decision margins."""
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)
    else:
        z = model.decision_function(x)
        if z.ndim == ONE:
            z = np.column_stack([np.zeros_like(z), z])
        p = softmax(z, axis=COLUMNS)
    if not np.isfinite(p).all():
        raise ValueError(f"Non-finite scores from {type(model).__name__}. Check training support.")
    out = np.zeros(mask.shape)
    out[:, [list(modes).index(c) for c in model.classes_]] = p
    return normalize(out, mask)


def normalize(scores, mask):
    if not mask.any(axis=COLUMNS).all():
        raise ValueError("A task has no available alternative.")
    p = np.where(mask, np.maximum(scores, np.finfo(float).eps), ZERO)
    return p / p.sum(axis=COLUMNS, keepdims=True)
