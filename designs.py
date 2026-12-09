"""Draw retained task rows from an internal benchmark. Keep original indices for local linkage."""
from numerics import COLUMNS, ONE, ZERO
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from surveys import SURVEYS


def random_design_draw(benchmark, size, *, seed=None):
    return benchmark.sample(n=size, replace=False, random_state=seed)


def structural_draw(name, benchmark, size, *, rules, seed=None):
    """Apply the lowest overlapping draw weight and preserve observed category coverage.

    rules maps profile fields to dictionaries of source codes and relative draw weights.
    Integer cell counts minimise absolute rounding error subject to coverage and capacity.
    """
    fields = list(SURVEYS[name]["profile"])
    if not set(rules) <= set(fields):
        raise ValueError("Draw rules must use profile fields.")
    groups = benchmark.groupby(fields, observed=True, dropna=False, sort=False).indices
    profiles = pd.DataFrame(list(groups), columns=fields)
    capacity = np.array([len(g) for g in groups.values()])
    weights = np.ones(len(groups))
    for field, mapping in rules.items():
        weights = np.minimum(weights, profiles[field].map(mapping).fillna(ONE).to_numpy())
    mass = weights * capacity
    if (mass < ZERO).any() or not mass.sum() or not ZERO < size <= len(benchmark):
        raise ValueError("Invalid draw weights or sample size.")
    target = size * mass / mass.sum()
    coverage = pd.get_dummies(profiles, columns=fields, dummy_na=True, dtype=float).to_numpy().T
    coverage = sparse.csr_matrix(coverage[coverage.any(axis=COLUMNS)])
    n = len(groups)
    eye = sparse.eye(n)
    # The second block of variables bounds absolute departures from fractional quotas.
    constraints = [
        LinearConstraint(np.r_[np.ones(n), np.zeros(n)], size, size),
        LinearConstraint(sparse.hstack([coverage, coverage * ZERO]), ONE, np.inf),
        LinearConstraint(sparse.hstack([eye, -eye]), -np.inf, target),
        LinearConstraint(sparse.hstack([eye, eye]), target, np.inf),
    ]
    result = milp(np.r_[np.zeros(n), np.ones(n)], integrality=np.r_[np.ones(n), np.zeros(n)],
                  bounds=Bounds(ZERO, np.r_[capacity, np.full(n, np.inf)]), constraints=constraints)
    if not result.success:
        raise ValueError("No feasible structural draw. " + result.message)
    rng = np.random.default_rng(seed)
    counts = np.rint(result.x[:n]).astype(int)
    indices = np.concatenate([rng.choice(g, k, replace=False)
                              for g, k in zip(groups.values(), counts, strict=True)])
    return benchmark.iloc[rng.permutation(indices)]
