"""Make a "changed" copy of the test set (assignment step 8) or a dirty one (bad-data injection).

Every scenario keeps the episode key and the label, so the changed file can be replayed through the
API with scripts/replay.py and scored with the same metrics as the clean test set.

Scenarios
    changed      the assignment's change, both edits below together (default)
    random_age   age_days replaced by uniform random ages from 0 to 20 years
    swap         intake_type and intake_condition values swapped with each other
    dirty        bad-data injection: 3% of rows get an impossible age (-30 or 40,000 days),
                 2% get an invalid sex value, and the color column is dropped entirely

    python -m scripts.make_changed_test                       # data/processed/test_set_changed.parquet
    python -m scripts.make_changed_test --scenario dirty      # data/processed/test_set_dirty.parquet

Why these edits: age and intake condition carry most of the signal (they are the rule baseline), so
breaking them should visibly hurt PR-AUC and recall. Swapping type and condition sends category
values the encoder never saw ("Normal" as an intake_type), which the API still scores, so only
monitoring can catch it. The dirty scenario checks the other path: values the API must refuse.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = ("changed", "random_age", "swap", "dirty")
MAX_RANDOM_AGE = 20 * 365


def random_age(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = rows.copy()
    rows["age_days"] = rng.integers(0, MAX_RANDOM_AGE + 1, len(rows)).astype(float)
    return rows


def swap(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows[["intake_type", "intake_condition"]] = rows[["intake_condition", "intake_type"]].to_numpy()
    return rows


def dirty(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = rows.copy()
    n = len(rows)
    bad_age = rng.choice(n, size=max(1, round(0.03 * n)), replace=False)
    rows.loc[rows.index[bad_age], "age_days"] = rng.choice([-30.0, 40_000.0], size=len(bad_age))
    rest = np.setdiff1d(np.arange(n), bad_age)
    bad_sex = rng.choice(rest, size=max(1, round(0.02 * n)), replace=False)
    rows["sex"] = rows["sex"].astype(object)
    rows.loc[rows.index[bad_sex], "sex"] = "Neutered Male"     # legacy format the contract does not allow
    return rows.drop(columns=["color"])


def make(rows: pd.DataFrame, scenario: str, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    if scenario == "changed":
        out = swap(random_age(rows, rng))
    elif scenario == "random_age":
        out = random_age(rows, rng)
    elif scenario == "swap":
        out = swap(rows)
    elif scenario == "dirty":
        out = dirty(rows, rng)
    else:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    summary = dict(scenario=scenario, seed=seed, rows=len(out), changes={})
    for col in ["age_days", "intake_type", "intake_condition", "sex", "color"]:
        if col not in out:
            summary["changes"][col] = "column removed"
            continue
        before, after = rows[col].astype(object), out[col].astype(object)
        changed = ~((before == after) | (before.isna() & after.isna()))
        if changed.any():
            summary["changes"][col] = f"{int(changed.sum()):,} of {len(out):,} rows changed"
    return out, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("data/processed/test_set.parquet"))
    parser.add_argument("--scenario", choices=SCENARIOS, default="changed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    rows = pd.read_parquet(args.input)
    out, summary = make(rows, args.scenario, args.seed)
    path = args.out or args.input.with_name(f"test_set_{args.scenario}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    summary["output"] = str(path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
