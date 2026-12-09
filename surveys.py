"""Read questionnaire codes, utility specifications and audit contrasts from the data mappings."""
import json
from pathlib import Path

from numerics import ONE, ZERO


DATA = Path(__file__).resolve().parent / "data"


def load_spec(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    for field in ("options", "availability"):
        spec[field] = {int(code): value for code, value in spec[field].items()}
    for field in ("profile", "ordinal", "cells", "cost", "time"):
        spec[field] = tuple(spec[field])
    spec["mnl"] = tuple(spec["utility"])
    return spec


SURVEYS = {path.parent.name: load_spec(path) for path in DATA.glob("*/survey.json")}
SWISSMETRO = SURVEYS["swissmetro"]


def utility_terms(survey, frame):
    """Resolve the mapped terms in option order. Omitted alternatives are reference terms."""
    def value(rule):
        if rule == "intercept":
            return ONE
        if isinstance(rule, str):
            return frame[rule]
        if "mean" in rule:
            return frame[rule["mean"]].mean(axis="columns")
        field = rule.get("field")
        if "prefix" in rule:
            field, = [c for c in frame if c.startswith(rule["prefix"])]
        series = frame[field]
        if "equals" in rule:
            return series.eq(rule["equals"])
        if "covered_by" in rule:
            return series.mask(frame[rule["covered_by"]].eq(survey["available_code"]), ZERO)
        if "order" in rule:
            return series.str.strip().map({label: rank for rank, label in enumerate(rule["order"])})
        raise ValueError(f"Unknown utility mapping for {field}.")

    return {term: tuple(value(mapping[m]) if m in mapping else ZERO
                        for m in survey["options"].values())
            for term, mapping in survey["utility"].items()}
