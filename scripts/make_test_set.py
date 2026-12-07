"""Export the held-out test cohort as a file that can be replayed through the deployed API.

Uses the same intake window and label cutoff as src/modeling/train.py (intakes 2024-01-01 to
2025-03-31, outcomes known through 2025-05-05), so the metric from the API can be compared with the
offline evaluation.

    python -m scripts.make_test_set            # writes data/processed/test_set.parquet
"""
import argparse
from pathlib import Path

from src.modeling.evaluation import cohort
from src.modeling.features import INPUTS
from src.modeling.train import legacy_events

KEY = ["source", "animal_id", "intake_time"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/test_set.parquet"))
    args = parser.parse_args()

    intakes, outcomes = [legacy_events(args.interim / f"{kind}_clean.parquet") for kind in ("intakes", "outcomes")]
    test, counts = cohort(intakes, outcomes, "2024-01-01", "2025-04-01", "2025-05-06")
    columns = KEY + [c for c in INPUTS if c not in KEY] + ["label", "label_status"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    test[columns].to_parquet(args.out, index=False)
    print(f"Saved {args.out}: {counts['labelled']:,} labelled episodes, {counts['positives']:,} long stays")


if __name__ == "__main__":
    main()
