"""Optional Swissmetro consistency review. Model proposals stay separate from accepted edits."""
from numerics import ONE
import csv
import json
import re
from numbers import Real
from pathlib import Path

import numpy as np

from surveys import DATA, SWISSMETRO


def training_pairs(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for line in source:
            item = json.loads(line)
            yield [
                {"role": "user", "content": item["instruction"] + "\n" + item["input"]},
                {"role": "assistant", "content": item["output"]},
            ]


def train_adapter(base, pairs, output, *, training_args, peft_config):
    """Fit an adapter to local instruction–response pairs with caller-supplied training settings."""
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTTrainer

    data = Dataset.from_list([{"prompt": [user], "completion": [answer]}
                              for user, answer in training_pairs(pairs)])
    tokenizer = AutoTokenizer.from_pretrained(base)
    trainer = SFTTrainer(model=base, args=training_args, train_dataset=data,
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
    trainer.save_model(output)
    tokenizer.save_pretrained(output)


def load_adapter(directory):
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoPeftModelForCausalLM.from_pretrained(directory, device_map="auto")
    return model.eval(), tokenizer


def aliases():
    path = DATA / "swissmetro/fields.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["field"]: r["analysis_field"] for r in csv.DictReader(f)}


REVIEW = SWISSMETRO["review"]
CONTEXT = REVIEW["context"]
MODES = REVIEW["modes"]
CONTINUOUS = set(REVIEW["continuous"])
EDITABLE = set(CONTEXT) | CONTINUOUS | set(REVIEW["categorical"])


def prompt(row, provisional, names):
    def select(fields):
        return {names[k]: row[k] for k in fields}

    options = SWISSMETRO["options"]
    available = {options[m]: bool(row[c]) for m, c in SWISSMETRO["availability"].items()}
    attributes = {label: select(sorted(k for k in EDITABLE if k.startswith(prefix + "_")))
                  for prefix, label in MODES.items() if available[label]}
    task = dict(traveler_profile=select(SWISSMETRO["profile"]), trip_context=select(CONTEXT),
                mode_availability=available, mode_attributes=attributes, observed_choice=options[provisional])
    return (
        "Review this Swissmetro task for demographic, availability, attribute or behavioural conflicts. "
        "Return one JSON object with is_reasonable (boolean), conflict_type (text), severity_level "
        f"(one of {REVIEW['severity']}), reasoning (text) and suggested_changes (field to value). "
        "Use the supplied field names and codes. Only propose necessary changes to trip context or "
        "available mode attributes. Leave the provisional choice and profile unchanged.\n"
        + json.dumps(task, default=lambda v: v.item(), allow_nan=False)
    )


def generate(adapter, message, settings):
    model, tokenizer = adapter
    text = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    tokens = model.generate(**inputs, **settings)
    prompt_length = inputs["input_ids"].size(dim=-ONE)
    sequence, *_ = tokens
    return tokenizer.decode(sequence[prompt_length:], skip_special_tokens=True)


def parse(text):
    *_, body = text.rpartition("</think>")
    body = body.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(?P<message>.*?)\s*```", body, re.S)

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate proposal key.")
        return dict(pairs)

    def invalid_number(value):
        raise ValueError(f"Invalid JSON number {value}")

    reply = json.loads(fenced.group("message") if fenced else body, object_pairs_hook=unique,
                       parse_constant=invalid_number)
    fields = {"is_reasonable", "conflict_type", "severity_level", "reasoning", "suggested_changes"}
    if not (isinstance(reply, dict) and set(reply) == fields
            and type(reply["is_reasonable"]) is bool
            and isinstance(reply["conflict_type"], str) and isinstance(reply["reasoning"], str)
            and type(reply["severity_level"]) is int and reply["severity_level"] in REVIEW["severity"]
            and isinstance(reply["suggested_changes"], dict)):
        raise ValueError("Invalid review schema.")
    return reply


def check(row, col, value, donors):
    if col not in EDITABLE:
        return "protected or unsupported field"
    prefix, *_ = col.partition("_")
    if prefix in MODES:
        flag = prefix + "_AV"
        if not row[flag]:
            return "unavailable option"
        donors = donors.loc[donors[flag].eq(SWISSMETRO["available_code"])]
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        return "invalid type"
    support = donors[col].dropna()
    if col in CONTINUOUS:
        if not support.min() <= value <= support.max():
            return "outside donor range"
    elif not support.eq(value).any():
        return "unsupported category"
    return None


def apply_reply(row_idx, row, text, donors, names):
    lookup = {**{k: k for k in names}, **{v: k for k, v in names.items()}}
    edits, log = {}, []

    def record(status, rule, key=None, col=None, value=None):
        log.append(dict(row_idx=row_idx, lora_key=key, csv_col=col, new_value=value,
                        old_value=row.get(col), status=status, rule=rule))

    try:
        reply = parse(text)
    except ValueError:
        record("rejected", "invalid JSON or schema")
        return edits, log
    changes = reply["suggested_changes"]
    if not changes:
        record("unchanged", "no edits proposed")
    targets = [lookup.get(key) for key in changes]
    for key, value in changes.items():
        col = lookup.get(key)
        reason = check(row, col, value, donors)
        if col and targets.count(col) > ONE:
            reason = "multiple edits to one field"
        if reply["is_reasonable"]:
            reason = "inconsistent review"
        if reason:
            record("rejected", reason, key, col, value)
        elif row[col] == value:
            record("unchanged", "same value", key, col, value)
        else:
            edits[col] = value
            record("accepted", "supported edit", key, col, value)
    return edits, log


def review(tasks, links, donors, adapter, settings):
    names = aliases()
    edited = tasks.copy()
    for field in CONTINUOUS:
        edited[field] = edited[field].astype(float)
    proposals, decisions = [], []
    for i, row in tasks.iterrows():
        text = generate(adapter, prompt(row, links.at[i, "provisional_choice"], names), settings)
        changes, log = apply_reply(i, row, text, donors, names)
        for field, value in changes.items():
            edited.at[i, field] = value
        proposals.append(text)
        decisions.append(log)
    return edited, links.assign(proposal=proposals, edits=decisions)
