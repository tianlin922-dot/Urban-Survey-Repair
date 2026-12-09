"""Shared arithmetic for probability vectors and distribution comparisons."""
import numpy as np
from scipy.constants import centi


ZERO = np.add.identity
ONE = np.multiply.identity
TWO = ONE + ONE
ROWS, COLUMNS = ZERO, ONE


def percentage_points(difference):
    return difference / centi


def total_variation(left, right):
    difference = left.sub(right, fill_value=ZERO)
    return difference.abs().sum() / TWO


def defined_mean(values, support):
    """An empty comparison set has undefined error. Reject accidental missing values on support."""
    selected = np.asarray(values)[np.asarray(support, dtype=bool)]
    if not selected.size:
        return np.nan
    if not np.isfinite(selected).all():
        raise ValueError("Non-finite error inside the declared support.")
    return selected.sum() / selected.size
