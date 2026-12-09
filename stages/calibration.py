"""Estimate choice probabilities, calibrate within cells and allocate feasible labels."""
from numerics import COLUMNS, ONE, ROWS, ZERO
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

from stages.borrowing import availability
from stages.choice import design, features, fit_mnl, indicators, normalize, ordered_scores, probabilities


def demographic_weights(reference, merged, rows, fields):
    """Reference-to-merged cell ratios. A finite-sample correction keeps sparse cells usable."""
    def keys(d):
        return pd.MultiIndex.from_frame(d[list(fields)])

    def shares(d):
        return keys(d).value_counts(normalize=True).reindex(keys(rows), fill_value=ZERO).to_numpy()

    correction = ONE / len(merged)
    ratio = (shares(reference) + correction) / (shares(merged) + correction)
    return ratio / ratio.mean()


def predict_pair(survey, train, test, weights, seed):
    beta = fit_mnl(survey, train, weights)
    design_test, mask = design(survey, test)
    mnl = probabilities(design_test, mask, beta.to_numpy())
    x, z = features(survey, train, test)
    model = ExtraTreesClassifier(random_state=seed)
    model.fit(x, train[survey["choice"]], sample_weight=weights)
    return mnl, ordered_scores(model, z, survey["options"], mask)


def blend(survey, donors, tasks, weights, folds, seed):
    """Choose the mixing fraction by held-out donor log loss, then refit both models."""
    y = indicators(survey, donors)
    if y.sum(axis=ROWS).min() < folds:
        raise ValueError("Each option needs enough retained choices for stratified folds.")
    splits = StratifiedKFold(folds, shuffle=True, random_state=seed)
    mnl, ml = np.empty_like(y), np.empty_like(y)
    for train, valid in splits.split(donors, donors[survey["choice"]]):
        mnl[valid], ml[valid] = predict_pair(
            survey, donors.iloc[train], donors.iloc[valid], weights[train], seed
        )

    def loss(fraction):
        p = fraction * mnl + (ONE - fraction) * ml
        chosen = np.sum(p * y, axis=COLUMNS)
        return -np.average(np.log(np.maximum(chosen, np.finfo(float).tiny)), weights=weights)

    fit = minimize_scalar(loss, bounds=(ZERO, ONE), method="bounded")
    if not fit.success:
        raise RuntimeError(fit.message)
    fraction = min((ZERO, fit.x, ONE), key=loss)
    a, b = predict_pair(survey, donors, tasks, weights, seed)
    return fraction * a + (ONE - fraction) * b, fraction


def rake(p, mask, target, prior, strength, iterations):
    """Pool the cell mean, then repeatedly match donor-supported option shares."""
    pooled = (p.sum(axis=ROWS) + strength * prior) / (len(p) + strength)
    for desired in [pooled] + [target] * iterations:
        current = p.mean(axis=ROWS)
        ratio = np.divide(desired, current, out=np.zeros_like(current), where=current > ZERO)
        p = normalize(p * ratio, mask)
    return p


def quotas(shares, size):
    raw = size * shares / np.sum(shares)
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:size - counts.sum()]] += ONE
    return counts


def allocate(p, mask, target, rng=None):
    """Minimise quota shortfall first, then maximise likelihood on feasible task–option edges."""
    n, modes = p.shape
    row, mode = np.nonzero(mask)
    cost = -np.log(np.maximum(p[row, mode], np.finfo(float).tiny))
    if rng is not None:
        cost -= rng.gumbel(size=len(cost))
    # The transport matrix is integral. Overflow absorbs infeasible quotas without opening blocked edges.
    edges = np.arange(len(row))
    unit = np.ones_like(edges)
    tasks = sparse.coo_matrix((unit, (row, edges)), shape=(n, len(edges)))
    choices = sparse.coo_matrix((unit, (mode, edges)), shape=(modes, len(edges)))
    constraints = sparse.bmat([[tasks, None], [choices, -sparse.eye(modes)]], format="csr")
    penalty = n * np.ptp(cost) + ONE
    result = linprog(np.r_[cost, np.full(modes, penalty)],
                     A_eq=constraints[:n], b_eq=np.ones(n),
                     A_ub=constraints[n:], b_ub=quotas(target, n), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    selected = np.rint(result.x[edges]).astype(bool)
    if not np.array_equal(row[selected], np.arange(n)):
        raise RuntimeError("Expected one feasible label per task.")
    return mode[selected]


def select_labels(p, mask, target, rng, attempts, donor_share):
    """When sampling alternatives, rank allocations against observed donors in the cell."""
    def loss(labels):
        shares = np.bincount(labels, minlength=p.shape[COLUMNS]) / len(labels)
        mismatch = np.sum(np.square(shares - donor_share))
        likelihood = -np.log(p[np.arange(len(labels)), labels]).mean()
        return mismatch, likelihood

    candidates = (allocate(p, mask, target, rng) for _ in range(attempts))
    return min(candidates, key=loss)


def calibrate(survey, donors, tasks, provisional, reference, merged, *, folds, strength,
              iterations, seed, prior=None, prior_weight=None, sample=False, cells=None,
              attempts=ONE, donor_weights=None, added_weights=None):
    fields = list(cells or survey["cells"])
    if not set(fields) <= set(survey["profile"]) or strength < ZERO or iterations < ZERO:
        raise ValueError("Use profile cells and nonnegative pooling and raking settings.")
    if attempts < ONE or (attempts > ONE and not sample):
        raise ValueError("Multiple allocation attempts require sampling.")

    def weights(rows, supplied):
        if supplied is None:
            return demographic_weights(reference, merged, rows, fields)
        values = np.asarray(supplied, dtype=float)
        if values.shape != (len(rows),) or not np.isfinite(values).all() or (values <= ZERO).any():
            raise ValueError("Supply one positive finite weight per eligible row.")
        return values / values.mean()

    w = weights(donors, donor_weights)
    added_w = weights(tasks, added_weights)
    p, fraction = blend(survey, donors, tasks, w, folds, seed)
    mask = availability(tasks, survey).to_numpy()
    if prior is not None:
        if prior_weight is None or not ZERO <= prior_weight <= ONE:
            raise ValueError("Supply a local prior weight in the unit interval.")
        p = (ONE - prior_weight) * p + prior_weight * prior
    p = normalize(p, mask)
    outcomes = indicators(survey, donors)
    global_share = np.average(outcomes, axis=ROWS, weights=w)
    observed = donors.groupby(fields, dropna=False, observed=True).indices
    modes = np.array(list(survey["options"]))
    borrowed = provisional.to_numpy()[:, None] == modes
    labels = np.empty(len(tasks), dtype=modes.dtype)
    rng = np.random.default_rng(seed) if sample else None
    for key, idx in tasks.groupby(fields, dropna=False, observed=True).indices.items():
        counts = added_w[idx] @ borrowed[idx]
        target = (counts + strength * global_share) / (counts.sum() + strength)
        p[idx] = rake(p[idx], mask[idx], target, global_share, strength, iterations)
        nearby = observed.get(key)
        share = global_share if nearby is None else np.average(outcomes[nearby], axis=ROWS, weights=w[nearby])
        labels[idx] = modes[select_labels(p[idx], mask[idx], target, rng, attempts, share)]
    return labels, pd.DataFrame(p, columns=survey["options"].values()), fraction
