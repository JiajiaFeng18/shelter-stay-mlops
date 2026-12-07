"""Export post-migration intakes (ShelterBuddy, source "new") for drift and performance monitoring.

The model was trained and tested on the legacy system. After the May 2025 migration, intakes come
from ShelterBuddy with different field formats, so this is the real-world drift case. Labels are
built with the same rule as training (src/data/label.py) using every event known today; episodes
still pending get no label and are only used for drift.

Two files, the way production sees them: the intakes are sent to the API at intake time, and the
labels only become known 30+ days later, when the monitoring job backfills them.

    python -m scripts.make_migration_set   # data/processed/migration_set.parquet (+ migration_labels.parquet)
    python -m scripts.replay --input data/processed/migration_set.parquet --name migration
    python -m src.monitoring.job --tag migration --reference-tag clean_test \
        --labels data/processed/migration_labels.parquet --pushgateway 127.0.0.1:9091
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data.label import build_stays
from src.modeling.features import INPUTS

KEY = ["source", "animal_id", "intake_time"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/migration_set.parquet"))
    args = parser.parse_args()

    intakes = pd.read_parquet(args.interim / "intakes_clean.parquet")
    outcomes = pd.read_parquet(args.interim / "outcomes_clean.parquet")
    stays = build_stays(intakes, outcomes)
    new = stays[stays["source"].eq("new")].copy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new[KEY + [c for c in INPUTS if c not in KEY]].to_parquet(args.out, index=False)
    labelled = new["label"].notna()
    labels_path = args.out.with_name("migration_labels.parquet")
    new.loc[labelled, KEY + ["label", "label_status"]].to_parquet(labels_path, index=False)
    print(f"Saved {args.out}: {len(new):,} ShelterBuddy episodes "
          f"({new['intake_time'].min():%Y-%m-%d} to {new['intake_time'].max():%Y-%m-%d}), "
          f"{int(labelled.sum()):,} labelled, {int(new.loc[labelled, 'label'].sum()):,} long stays "
          f"(labels in {labels_path})")


if __name__ == "__main__":
    main()
