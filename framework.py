"""Shared four-stage workflow. Inputs are local tables in the documented questionnaire coding."""
from numerics import ONE
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from lora.auditor import load_adapter, review
from stages.alignment import align
from stages.borrowing import borrow, eligible, local_prior
from stages.calibration import calibrate
from surveys import SURVEYS


def survey_fields(name):
    """Limit donor transfer and prediction to documented survey fields."""
    path = Path(__file__).resolve().parent / "data" / name / "fields.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [entry["field"] for entry in csv.DictReader(f)]


def repair(name, retained, reference, *, neighbours, folds, strength, iterations,
           target_size=None, pool_size=None, seed=None, dependence_weight=ONE, borrowing=None, cells=None,
           adapter=None, generation=None, prior_weight=None, reliability=None, sample=False,
           attempts=ONE, donor_weights=None, added_weights=None):
    """Return retained tasks followed by additions, and a local audit table for the additions.

    Only profile columns are read from reference. Supply a target size when its row count
    differs from the desired merged size. Keep the evaluation benchmark outside this call.
    """
    survey = SURVEYS[name]
    fields = list(survey["profile"])
    reference = reference[fields].reset_index(drop=True)
    observed = retained[fields].reset_index(drop=True)
    count = (len(reference) if target_size is None else target_size) - len(observed)
    rng = np.random.default_rng(seed)
    candidates = count if pool_size is None else pool_size

    # Generate supplementary profiles without changing any retained tasks.
    additions = align(observed, reference, count, candidates, rng, dependence_weight)
    merged = pd.concat([observed, additions], ignore_index=True)

    # Only observed, feasible choices can supply donor blocks or supervision.
    source = retained.loc[:, survey_fields(name)]
    donors = source.loc[eligible(source, survey)]
    tasks, audit = borrow(survey, donors, additions, neighbours, rng,
                          reference=reference, **(borrowing or {}))

    # Optional Swissmetro review and a fresh neighbour search on the resulting tasks.
    prior = None
    if adapter is not None:
        if name != "swissmetro" or prior_weight is None:
            raise ValueError("The review requires Swissmetro and a local prior weight.")
        model = load_adapter(adapter) if isinstance(adapter, (str, Path)) else adapter
        tasks, audit = review(tasks, audit, donors, model, generation or {})
        prior = local_prior(survey, donors, tasks, neighbours, **(reliability or {}))

    # Use held-out donor predictions and cell targets to allocate available options.
    labels, probabilities, fraction = calibrate(
        survey, donors, tasks, audit.provisional_choice, reference, merged,
        folds=folds, strength=strength, iterations=iterations, seed=seed, cells=cells,
        prior=prior, prior_weight=prior_weight, sample=sample, attempts=attempts,
        donor_weights=donor_weights, added_weights=added_weights,
    )
    tasks[survey["choice"]] = labels
    combined = pd.concat([retained, tasks.reindex(columns=retained.columns)], ignore_index=True)
    audit = audit.assign(final_choice=labels, mnl_weight=fraction).join(probabilities.add_prefix("p_"))
    audit.index = combined.index[len(retained):]
    if "edits" in audit:
        for index, decisions in audit.edits.items():
            for decision in decisions:
                decision["row_idx"] = index
    return combined, audit
