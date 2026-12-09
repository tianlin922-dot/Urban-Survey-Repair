"""Fill marginal deficits and restore dependence with a Gaussian copula."""
from numerics import COLUMNS, ONE, ROWS, TWO, ZERO
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, softmax


def normal_scores(frame):
    return ndtri(frame.rank(method="average").to_numpy() / (len(frame) + ONE))


def correlation(scores):
    centered = scores - scores.mean(axis=ROWS)
    length = np.linalg.norm(centered, axis=ROWS)
    unit = centered / np.where(length, length, ONE)
    result = unit.T @ unit
    np.fill_diagonal(result, ONE)
    return result


def nearest_correlation(matrix):
    values, vectors = np.linalg.eigh(matrix)
    positive = (vectors * values.clip(min=ZERO)) @ vectors.T
    scale = np.sqrt(np.diag(positive))
    return positive / np.outer(scale, scale)


def marginal_deficit(observed, reference, target):
    desired = reference.value_counts(normalize=True, sort=False).sort_index() * target
    retained = observed.value_counts().reindex(desired.index, fill_value=ZERO)
    deficit = (desired - retained).clip(lower=ZERO)
    return deficit / deficit.sum()


def balance(observed, reference, pool, count, dependence_weight):
    """Tilt candidate weights towards missing marginal and joint moments."""
    joined = pd.concat([reference, observed, pool], ignore_index=True)
    margins = pd.get_dummies(joined, columns=list(joined), dtype=float).to_numpy()
    z = normal_scores(joined)
    left, right = np.triu_indices(z.shape[COLUMNS], k=ONE)
    if dependence_weight < ZERO:
        raise ValueError("The dependence weight must be nonnegative.")
    joint = np.sqrt(dependence_weight) * z[:, left] * z[:, right]
    moments = np.column_stack([margins, joint])
    ref, kept, candidates = np.split(moments, [len(reference), len(reference) + len(observed)])
    target = ((len(kept) + count) * ref.mean(axis=ROWS) - kept.sum(axis=ROWS)) / count

    def objective(offset):
        weights = softmax(candidates @ offset)
        error = weights @ candidates - target
        projected = candidates @ error
        gradient = candidates.T @ (weights * (projected - weights @ projected))
        return error @ error, TWO * gradient

    fit = minimize(objective, np.zeros(candidates.shape[COLUMNS]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return softmax(candidates @ fit.x)


def align(observed, reference, count, pool_size, rng, dependence_weight=ONE):
    """The caller passes only profile fields. The result contains additions only."""
    if observed.empty or reference.empty or count <= ZERO or pool_size < count:
        raise ValueError("Supply observed profiles, reference profiles and a sufficient candidate pool.")
    if observed.isna().any().any() or reference.isna().any().any():
        raise ValueError("Represent unknown profile categories explicitly.")
    total = len(observed) + count
    reference_corr = correlation(normal_scores(reference))
    observed_corr = correlation(normal_scores(observed))
    compensation = (total * reference_corr - len(observed) * observed_corr) / count
    covariance = nearest_correlation(compensation)
    draws = rng.multivariate_normal(np.zeros(len(reference.columns)), covariance, size=pool_size)

    pool = {}
    for column, uniforms in zip(reference, ndtr(draws.T), strict=True):
        margins = marginal_deficit(observed[column], reference[column], total)
        cumulative = margins.cumsum().to_numpy()
        cumulative[-ONE] = ONE
        pool[column] = margins.index.to_numpy()[np.searchsorted(cumulative, uniforms)]
    pool = pd.DataFrame(pool)
    weights = balance(observed, reference, pool, count, dependence_weight)
    # Systematic resampling keeps the requested size while reducing rounding noise.
    positions = (np.arange(count) + rng.random()) / count
    cumulative = weights.cumsum()
    cumulative[-ONE] = ONE
    return pool.iloc[np.searchsorted(cumulative, positions)].reset_index(drop=True)
