"""Fixed-design audits. Keep each named contrast even when a group has no eligible tasks."""
import numpy as np
import pandas as pd

from numerics import defined_mean, percentage_points, total_variation
from surveys import SURVEYS


def in_group(name, row, **criteria):
    groups = SURVEYS[name]["groups"]
    return all(float(row[field]) in groups[field][level] for field, level in criteria.items())


def group_masks(name, frame):
    survey = SURVEYS[name]
    masks = {}
    for label, definition in survey["audit"]["groups"].items():
        field, *parts = definition
        if field in survey["groups"]:
            level, = parts
            masks[label] = frame[field].isin(survey["groups"][field][level])
        else:
            mask = masks[field].copy()
            for part in parts:
                mask &= masks[part]
            masks[label] = mask
    return masks


def gaps(name, frame):
    """Count eligible tasks on each side. A nonempty group can have a zero option share."""
    survey = SURVEYS[name]
    spec = survey["audit"]
    masks = group_masks(name, frame)
    choice = frame[survey["choice"]]
    valid = choice.isin(survey["options"]) if spec["valid_choices_only"] else choice.notna()
    codes = {label: code for code, label in survey["options"].items()}
    records = []
    for group, comparison, modes in spec["contrasts"]:
        left = masks[group]
        right = ~left if comparison == "others" else masks[comparison]
        a, b = choice[left & valid], choice[right & valid]
        for mode in modes:
            gap = np.nan
            if len(a) and len(b):
                gap = percentage_points(a.eq(codes[mode]).mean() - b.eq(codes[mode]).mean())
            records.append(dict(group=group, comparison=comparison, option=mode,
                                group_n=len(a), comparison_n=len(b), gap_pp=gap))
    table = pd.DataFrame(records).set_index(["group", "comparison", "option"], verify_integrity=True)
    return table


def compare_gaps(benchmark, missing, repaired):
    """Match contrast keys within a design and expose both denominators in Supplementary Eq. S37."""
    for table in (benchmark, missing, repaired):
        if not table.index.is_unique or set(table.index) != set(benchmark.index):
            raise ValueError("All conditions must list the same planned contrast keys exactly once.")
    detail = pd.concat([table.add_prefix(arm + "_") for arm, table in
                        (("benchmark", benchmark), ("missing", missing), ("repaired", repaired))],
                       axis="columns").reindex(benchmark.index)
    ref = detail.benchmark_gap_pp
    for arm in ("missing", "repaired"):
        gap = detail[arm + "_gap_pp"]
        detail[arm + "_estimable"] = np.isfinite(ref) & np.isfinite(gap)
        detail[arm + "_error_pp"] = (gap - ref).abs()
    before, after = detail.missing_estimable, detail.repaired_estimable
    common = before & after
    detail["common"] = common
    detail["status"] = np.select(
        [~np.isfinite(ref), common, ~before & after, before & ~after],
        ["benchmark_unavailable", "both", "newly_estimable", "no_longer_estimable"],
        default="neither",
    )

    def names(status):
        return tuple(detail.index[detail.status.eq(status)])

    rows = {}
    for arm in ("missing", "repaired"):
        support = detail[arm + "_estimable"]
        errors = detail[arm + "_error_pp"]
        rows[arm] = dict(
            planned_gaps=len(detail), estimable_gaps=int(support.sum()), common_gaps=int(common.sum()),
            choice_gap_mae_pp=defined_mean(errors, support),
            choice_gap_common_mae_pp=defined_mean(errors, common),
            newly_estimable=names("newly_estimable"), no_longer_estimable=names("no_longer_estimable"),
        )
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("condition"), detail


def choice_share_audit(name, benchmark, missing, repaired):
    """Return condition summaries and all planned contrasts, including unavailable ones."""
    return compare_gaps(*(gaps(name, frame) for frame in (benchmark, missing, repaired)))


def endpoints(name, frame):
    survey = SURVEYS[name]
    spec = survey["audit"]
    masks = group_masks(name, frame)
    visibility = np.array([masks[group].mean() for group in spec["visibility"]])
    tables = [frame.value_counts(fields, normalize=True, dropna=False) for fields in spec["tables"]]
    choice = frame[survey["choice"]]
    keys = spec["burden"]
    chosen = frame[keys].copy()
    for field in ("cost", "time"):
        chosen[field] = np.select([choice.eq(m) for m in survey["options"]],
                                  [frame[c] for c in survey[field]], default=np.nan)
    grouped = chosen.groupby(keys, observed=True)[["cost", "time"]]
    return visibility, tables, grouped.mean(), grouped.count()


def fixed_design(name, benchmark, missing, repaired, *, min_support, return_contrasts=False):
    """Supply the combined repaired sample. The minimum cell size applies only to cost and time."""
    summary, detail = choice_share_audit(name, benchmark, missing, repaired)
    vis, tables, means, counts = endpoints(name, benchmark)
    target = means.loc[counts.cost >= min_support]
    for arm, sample in (("missing", missing), ("repaired", repaired)):
        observed_vis, observed_tables, observed, _ = endpoints(name, sample)
        tvd = [total_variation(a, b) for a, b in zip(tables, observed_tables, strict=True)]
        errors = (target - observed.reindex(target.index)).abs()
        summary.loc[arm, "visibility_mae_pp"] = percentage_points(np.mean(abs(vis - observed_vis)))
        summary.loc[arm, "composite_tvd"] = np.mean(tvd)
        summary.loc[arm, "chosen_cost_mae"] = errors.cost.mean()
        summary.loc[arm, "chosen_time_mae_min"] = errors.time.mean()
        summary.loc[arm, "cost_cells"] = errors.cost.count()
        summary.loc[arm, "time_cells"] = errors.time.count()
    return (summary, detail) if return_contrasts else summary


def fixed_designs(name, designs, *, min_support):
    """Map each design ID to (benchmark, retained, additions). Compare within each design."""
    summaries, details = {}, {}
    for design, (benchmark, retained, additions) in designs.items():
        repaired = pd.concat([retained, additions], ignore_index=True)
        summaries[design], details[design] = fixed_design(
            name, benchmark, retained, repaired, min_support=min_support, return_contrasts=True
        )
    return pd.concat(summaries, names=["design"]), pd.concat(details, names=["design"])
