"""Step 8: map ShelterBuddy (new system) values onto the legacy vocabulary the model was trained on.

The model was trained on legacy-system intakes (2021-2023). After the May 2025 migration, the new
system records intake type, condition, breed and color with different names, e.g.
"ACO - Impound" instead of "Stray" or "American Pit Bull Terrier" instead of "Pit Bull Mix".
The model's one-hot encoder ignores values it has not seen, so without mapping these features
are effectively lost for every post-migration dog.

This script
  1. builds the legacy vocabulary from the training window (values seen >= MIN_COUNT times,
     the same threshold as the encoder's min_frequency),
  2. maps new-system values onto it with explicit rules (MAPPING_RULES) plus generic matching
     (case-insensitive; "X" vs "X Mix" for breeds, picking the more frequent legacy form;
     "A B" -> "A/B" for two-tone colors),
  3. exports every post-migration episode with mapped values (data/processed/migration_set_mapped.parquet),
     in the same format as scripts/make_migration_set.py, which exports the same episodes unmapped.
     Both use the same episode keys, so the same labels file scores both (see Usage),
  4. writes the mapping table and a coverage report to reports/data/,
  5. for values still not recognised, suggests the closest legacy values (mapping_suggestions.csv),
     so new rules are chosen from the real legacy spelling rather than guessed.

Usage (from the repo root, after src.data.clean):
    python -m src.data.harmonize                  # mapped set + reports/data/*.csv
    python -m scripts.make_migration_set          # unmapped set + migration_labels.parquet
    python -m scripts.replay --input data/processed/migration_set_mapped.parquet --name migration_mapped
    python -m src.monitoring.job --tag migration_mapped --reference-tag clean_test \
        --labels data/processed/migration_labels.parquet
Or run both migration replays with: bash scripts/monitoring_demo.sh migration
"""
import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from src.data.label import build_stays

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports/data")

KEY = ["source", "animal_id", "intake_time"]
# Same as src.modeling.features.INPUTS (checked in tests), kept here so the data step needs no ML libraries.
MODEL_INPUTS = ["intake_time", "age_days", "intake_type", "intake_condition", "sex", "neutered", "breed", "color"]
MAPPED_FIELDS = ["intake_type", "intake_condition", "breed", "color"]

TRAIN_START, TRAIN_STOP = "2021-01-01", "2024-01-01"   # same window the model is fitted on
MIN_COUNT = 10                                          # = OneHotEncoder(min_frequency=10)

# (field, new-system value, legacy value, basis). "assumed" rows are our best reading of the new
# category name and should be confirmed with the shelter; everything else is a renaming.
MAPPING_RULES = [
    ("intake_type", "ACO - Impound", "Stray", "assumed: animal control picked up a loose dog"),
    ("intake_type", "Ambulance", "Stray", "assumed: injured loose dog brought in by ambulance"),
    ("intake_type", "Community Animal - Field Services", "Stray", "assumed: loose dog found in the field"),
    ("intake_type", "ACO - Owner Surrender", "Owner Surrender", "owner surrender via animal control"),
    ("intake_type", "Ambulance - Owner Surrender", "Owner Surrender", "owner surrender via ambulance"),
    ("intake_type", "Humane Officer Surrendered", "Owner Surrender", "owner surrender via humane officer"),
    ("intake_type", "Returns", "Owner Surrender", "assumed: adopter returns a dog"),
    ("intake_type", "Agency", "Public Assist", "assumed: held for police or another agency"),
    ("intake_type", "Humane Officer", "Public Assist", "assumed: seizure or hold by humane officer"),
    ("intake_condition", "Neonate", "Neonatal", "renamed"),
    ("intake_condition", "MED ATTN", "Med Attn", "capitalisation"),
    ("intake_condition", "MEDICAL", "Medical", "capitalisation"),
    ("breed", "American Pit Bull Terrier", "Pit Bull", "renamed"),
    ("breed", "Chihuahua - Smooth", "Chihuahua Shorthair", "renamed"),
    ("breed", "Chihuahua - Long-hair", "Chihuahua Longhair", "renamed"),
    ("breed", "Poodle - Miniature", "Miniature Poodle", "renamed"),
    ("breed", "Poodle - Toy", "Toy Poodle", "renamed"),
    ("breed", "Poodle - Standard", "Standard Poodle", "renamed"),
    ("breed", "Dachshund - Smooth", "Dachshund", "renamed"),
    ("breed", "Dachshund - Long-haired", "Dachshund Longhair", "renamed"),
    ("breed", "Dachshund - Wire-haired", "Dachshund Wirehair", "renamed"),
    # Breeds below were chosen from reports/data/mapping_suggestions.csv: legacy names are often truncated.
    ("breed", "Anatolian Shepherd", "Anatol Shepherd", "legacy name truncated"),
    ("breed", "Doberman Pinscher", "Doberman Pinsch", "legacy name truncated"),
    ("breed", "Rhodesian Ridgeback", "Rhod Ridgeback", "legacy name truncated"),
    ("breed", "Schnauzer - Miniature", "Miniature Schnauzer", "renamed"),
    ("breed", "Catahoula Leopard Dog", "Catahoula", "renamed"),
    ("breed", "Belgian Shepherd Dog - Malinois", "Belgian Malinois", "renamed"),
    ("breed", "Jack Russell Terrier - Wire-haired", "Jack Russell Terrier", "coat variant dropped"),
    ("breed", "Fox Terrier - Wire-haired", "Wire Hair Fox Terrier", "renamed"),
    ("breed", "West Highland White Terrier", "West Highland", "legacy name truncated"),
    ("breed", "Coonhound - Redbone", "Redbone Hound", "renamed"),
    ("breed", "Flat Coated Retriever", "Flat Coat Retriever", "renamed"),
    ("breed", "German Shorthaired Pointer", "German Shorthair Pointer", "renamed"),
    ("breed", "Shar Pei", "Chinese Sharpei", "renamed"),
    ("color", "Brindle", "Brown Brindle", "assumed: brindle without a base color; legacy is mostly Brown Brindle"),
    ("color", "Tri Color", "Tricolor", "renamed"),
    ("color", "Grey", "Gray", "spelling"),
]


def legacy_vocabulary(intakes: pd.DataFrame) -> dict[str, pd.Series]:
    """Value counts per field in the legacy training window, keeping values seen >= MIN_COUNT times."""
    window = intakes[(intakes["source"] == "legacy")
                     & (intakes["intake_time"] >= TRAIN_START) & (intakes["intake_time"] < TRAIN_STOP)]
    vocab = {}
    for field in MAPPED_FIELDS:
        counts = window[field].dropna().astype(str).value_counts()
        vocab[field] = counts[counts >= MIN_COUNT]
    return vocab


def map_value(field: str, value, vocab: dict[str, pd.Series], explicit: dict) -> object:
    """Return the legacy spelling for one new-system value, or the value unchanged if none fits."""
    if pd.isna(value):
        return value
    counts = vocab[field]
    by_lower = {name.lower(): name for name in counts.index}
    target = explicit.get((field, value), value)
    candidates = [target]
    if field == "breed" and not str(target).lower().endswith(" mix"):
        candidates.append(f"{target} Mix")          # legacy records most dogs as "X Mix"
    if field == "color" and " " in str(target):
        candidates.append(str(target).replace(" ", "/"))   # "Black Brown" -> legacy "Black/Brown"
    found = [by_lower[c.lower()] for c in candidates if c.lower() in by_lower]
    if not found:
        return value
    return max(found, key=lambda name: counts[name])   # the more frequent legacy form


def harmonize(df: pd.DataFrame, vocab: dict[str, pd.Series]) -> pd.DataFrame:
    """Map the new-system rows of df onto the legacy vocabulary; legacy rows are left as they are."""
    explicit = {(field, new): legacy for field, new, legacy, _ in MAPPING_RULES}
    out = df.copy()
    is_new = out["source"] == "new"
    for field in MAPPED_FIELDS:
        out.loc[is_new, field] = out.loc[is_new, field].map(lambda v, f=field: map_value(f, v, vocab, explicit))
    return out


def coverage(df: pd.DataFrame, vocab: dict[str, pd.Series]) -> dict[str, float]:
    """Share of rows whose value the trained encoder recognises (missing counts as not recognised)."""
    return {field: float(df[field].astype("string").isin(vocab[field].index).fillna(False).mean())
            for field in MAPPED_FIELDS}


def mapping_table(raw: pd.DataFrame, mapped: pd.DataFrame, vocab: dict[str, pd.Series]) -> pd.DataFrame:
    """Every (field, new value) pair with what it became, how many episodes, and the rule's basis."""
    basis = {(field, new): note for field, new, _, note in MAPPING_RULES}
    rows = []
    for field in MAPPED_FIELDS:
        pairs = pd.DataFrame({"new_value": raw[field], "legacy_value": mapped[field]}).dropna()
        for (new_value, legacy_value), n in pairs.value_counts().items():
            changed = new_value != legacy_value
            rows.append({
                "field": field, "new_value": new_value, "legacy_value": legacy_value, "episodes": int(n),
                "recognised": legacy_value in vocab[field].index,
                "basis": basis.get((field, new_value), "generic match" if changed else
                                   ("same name" if legacy_value in vocab[field].index else "no legacy match")),
            })
    columns = ["field", "new_value", "legacy_value", "episodes", "recognised", "basis"]
    return pd.DataFrame(rows, columns=columns).sort_values(["field", "episodes"], ascending=[True, False])


def _tokens(text: str) -> list[str]:
    """Lower-case words, ignoring punctuation, "/" between colors and a trailing "Mix"."""
    words = re.sub(r"[^a-z0-9 ]", " ", str(text).lower().replace("/", " ")).split()
    return [w for w in words if w != "mix"]


def similarity(a: str, b: str) -> float:
    """Order-insensitive similarity: max of word overlap and fuzzy match of the sorted words.

    "Poodle - Miniature" vs "Miniature Poodle" -> 1.0; "Doberman Pinscher" vs "Doberman Pinsch" -> high.
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    overlap = len(set(ta) & set(tb)) / len(set(ta) | set(tb))
    fuzzy = SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    return round(max(overlap, fuzzy), 3)


def suggestions(table: pd.DataFrame, vocab: dict[str, pd.Series], top: int = 3) -> pd.DataFrame:
    """For each value still not recognised, list the most similar legacy values with their counts."""
    rows = []
    for _, item in table[~table["recognised"]].iterrows():
        counts = vocab[item["field"]]
        scored = sorted(((similarity(item["new_value"], name), name) for name in counts.index), reverse=True)
        for rank, (score, name) in enumerate(scored[:top], start=1):
            rows.append({"field": item["field"], "new_value": item["new_value"], "episodes": item["episodes"],
                         "rank": rank, "legacy_candidate": name, "similarity": score,
                         "legacy_count": int(counts[name])})
    columns = ["field", "new_value", "episodes", "rank", "legacy_candidate", "similarity", "legacy_count"]
    return (pd.DataFrame(rows, columns=columns)
            .sort_values(["episodes", "new_value", "rank"], ascending=[False, True, True]))


def run() -> dict:
    intakes = pd.read_parquet(INTERIM_DIR / "intakes_clean.parquet")
    outcomes = pd.read_parquet(INTERIM_DIR / "outcomes_clean.parquet")
    vocab = legacy_vocabulary(intakes)

    stays = build_stays(intakes, outcomes)            # labels as known at the latest data
    # All post-migration episodes, as in scripts/make_migration_set.py (pending ones only feed drift).
    new = stays[stays["source"] == "new"].reset_index(drop=True)
    raw = new[KEY + [c for c in MODEL_INPUTS if c not in KEY]]
    mapped = harmonize(raw, vocab)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    mapped.to_parquet(PROCESSED_DIR / "migration_set_mapped.parquet", index=False)

    table = mapping_table(raw, mapped, vocab)
    table.to_csv(REPORT_DIR / "schema_mapping.csv", index=False)

    legacy_test = stays[(stays["source"] == "legacy") & stays["label"].notna()
                        & (stays["intake_time"] >= "2024-01-01") & (stays["intake_time"] < "2025-04-01")]
    summary = pd.DataFrame({
        "legacy_test_2024": coverage(legacy_test, vocab),
        "new_system_raw": coverage(raw, vocab),
        "new_system_mapped": coverage(mapped, vocab),
    })
    summary.loc["intake_condition_missing"] = [legacy_test["intake_condition"].isna().mean(),
                                               raw["intake_condition"].isna().mean(),
                                               mapped["intake_condition"].isna().mean()]
    summary.round(3).to_csv(REPORT_DIR / "mapping_coverage.csv", index_label="field")

    print(f"Saved {PROCESSED_DIR}/migration_set_mapped.parquet: {len(mapped):,} post-migration episodes "
          f"({mapped['intake_time'].min():%Y-%m-%d} to {mapped['intake_time'].max():%Y-%m-%d})")
    print("\nShare of episodes whose value the model recognises:")
    print(summary.round(3).to_string())
    print("\nTop values still not recognised after mapping (episodes):")
    left = table[~table["recognised"]].sort_values("episodes", ascending=False)
    print(left[["field", "new_value", "episodes"]].head(30).to_string(index=False))

    suggest = suggestions(table, vocab)
    suggest.to_csv(REPORT_DIR / "mapping_suggestions.csv", index=False)
    print("\nClosest legacy values for the 40 most common unrecognised values "
          "(legacy_count = episodes in the 2021-2023 training window):")
    shown = suggest[suggest["new_value"].isin(left["new_value"].head(40))]
    print(shown[["field", "new_value", "episodes", "legacy_candidate", "similarity", "legacy_count"]]
          .to_string(index=False))
    return summary.to_dict()


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run()


if __name__ == "__main__":
    main()
