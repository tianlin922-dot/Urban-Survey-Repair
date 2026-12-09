"""Profile matching, joint donor transfer and post-review neighbour evidence."""
from numerics import COLUMNS, ONE, TWO, ZERO
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.neighbors import NearestNeighbors


def availability(tasks, survey):
    mask = pd.DataFrame(True, index=tasks.index, columns=list(survey["options"]))
    for mode, field in survey["availability"].items():
        mask[mode] = tasks[field].eq(survey["available_code"])
    return mask


def eligible(tasks, survey):
    choice = tasks[survey["choice"]]
    mask = availability(tasks, survey)
    return pd.concat([choice.eq(mode) & mask[mode] for mode in mask], axis="columns").any(axis="columns")


def distances(frame, ordinal, weights):
    """City-block distance gives range-scaled differences and weighted category mismatches."""
    blocks = []
    for field, values in frame.items():
        if field in ordinal:
            span = values.max() - values.min()
            block = ((values - values.min()) / span if span else values * ZERO).to_frame()
        else:
            # Each categorical mismatch changes two indicator entries.
            block = pd.get_dummies(values, dummy_na=True, dtype=float) / TWO
        blocks.append(block.to_numpy() * weights.get(field, ONE))
    return np.column_stack(blocks)


def neighbours(donors, additions, ordinal, k, weights=None, allowed=None):
    matrix = distances(pd.concat([donors, additions], ignore_index=True), ordinal, weights or {})
    train, query = np.split(matrix, [len(donors)])
    index = NearestNeighbors(metric="manhattan").fit(train)
    for row, point in enumerate(query):
        count = min(k, len(train))
        if count < ONE:
            raise ValueError("A nonempty donor pool and neighbourhood are required.")
        while True:
            dist, ids = index.kneighbors(point[None], n_neighbors=count)
            ids, = ids
            dist, = dist
            keep = allowed(row, ids) if allowed else np.ones(count, dtype=bool)
            if keep.sum() >= k or count == len(train):
                break
            count = min(len(train), count * TWO)
        if not keep.any():
            raise ValueError("No eligible donor for an added profile.")
        yield ids[keep][:k], dist[keep][:k]


def borrow(survey, donors, additions, k, rng, *, weights=None, temperature=None,
           reuse_limit=None, jitter=None, reference=None, support=None):
    fields = list(survey["profile"])
    choice = survey["choice"]
    used = np.zeros(len(donors), dtype=int)
    matched = []
    # Match on profiles only. Preserve availability when it is part of the profile.
    shared = set(fields).intersection(survey["availability"].values())

    def allowed(i, ids):
        ok = np.ones(len(ids), dtype=bool)
        for col in shared:
            ok &= donors[col].to_numpy()[ids] == additions.at[i, col]
        if reuse_limit is not None:
            ok &= used[ids] < reuse_limit
        return ok

    # Optional preference for a matching cell and cells under-represented among donors.
    cell = list(survey["cells"])
    target_keys = pd.MultiIndex.from_frame(additions[cell])
    donor_keys = pd.MultiIndex.from_frame(donors[cell])
    if support is not None:
        ref = reference.value_counts(cell, normalize=True)
        seen = donors.value_counts(cell, normalize=True)
        deficit = ref.sub(seen, fill_value=ZERO).clip(lower=ZERO).reindex(donor_keys, fill_value=ZERO).to_numpy()

    matches = neighbours(donors[fields], additions[fields], survey["ordinal"], k, weights, allowed)
    for ids, distance in matches:
        scale = temperature if temperature is not None else (distance.mean() or ONE)
        if scale <= ZERO:
            raise ValueError("Distance temperature must be positive.")
        score = -distance / scale
        if support is not None:
            same = donor_keys.take(ids) == target_keys[len(matched)]
            match_weight, deficit_weight = support
            score += match_weight * same + deficit_weight * deficit[ids]
        donor = rng.choice(ids, p=softmax(score))
        used[donor] += ONE
        matched.append(donor)

    block = donors.iloc[matched].reset_index(drop=True)
    provisional = block.pop(choice)
    context = block.drop(columns=fields + ["ID", "id"], errors="ignore")
    for col, spread in (jitter or {}).items():
        if col not in set(survey["time"] + survey["cost"]):
            raise ValueError("Only continuous task fields may be perturbed.")
        mode = list(survey["options"])[(survey["time"] if col in survey["time"] else survey["cost"]).index(col)]
        valid = availability(tasks=context.join(additions), survey=survey)[mode]
        observed = donors.loc[availability(donors, survey)[mode], col]
        shifted = context[col] + rng.normal(scale=spread, size=len(context))
        context[col] = shifted.clip(observed.min(), observed.max()).where(valid, context[col])
    tasks = pd.concat([additions, context], axis="columns")
    links = pd.DataFrame({"donor": donors.index.take(matched), "provisional_choice": provisional})
    return tasks, links


def local_prior(survey, donors, tasks, k, *, temperature=None, exponent=ONE, floor=ZERO):
    """Recompute neighbours from the current task block, including accepted edits."""
    modes = list(survey["options"])
    labels = pd.get_dummies(donors[survey["choice"]], dtype=float).reindex(columns=modes, fill_value=ZERO)
    columns = [c for c in tasks if c in donors and c not in ("ID", "id", survey["choice"])]
    ordinal = survey["ordinal"] + survey["cost"] + survey["time"] + tuple(survey.get("review", {}).get("continuous", ()))
    feasible = availability(tasks, survey).to_numpy()
    chosen = labels.to_numpy().argmax(axis=COLUMNS)

    def allowed(i, ids):
        return feasible[i, chosen[ids]]

    global_share = labels.mean().to_numpy()
    priors = []
    for ids, dist in neighbours(donors[columns], tasks[columns], ordinal, k, allowed=allowed):
        scale = temperature if temperature is not None else (dist.mean() or ONE)
        if scale <= ZERO or exponent <= ZERO or not ZERO <= floor <= ONE:
            raise ValueError("Check the local reliability settings.")
        reliability = np.clip(np.exp(-exponent * dist.min() / scale), floor, ONE)
        nearby = softmax(-dist / scale) @ labels.iloc[ids].to_numpy()
        priors.append(reliability * nearby + (ONE - reliability) * global_share)
    return np.asarray(priors)
