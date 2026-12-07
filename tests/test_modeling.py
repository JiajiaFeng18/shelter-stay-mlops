"""Regressions for the data/serving boundary and the ranking protocol."""
import numpy as np
import pandas as pd

from src.data.clean import clean_new_outcomes
from src.modeling.evaluation import cohort, ranking_metrics
from src.modeling.features import INPUTS, baseline_score, intake_features, preprocessor
from tests.test_label import intakes, outcomes


def test_train_cutoff_hides_future_exit_and_reintake():
    ins = intakes([("legacy", "long", "2022-10-01", "Stray", "Normal"),
                   ("legacy", "short", "2022-12-10", "Stray", "Normal"),
                   ("legacy", "pending", "2022-12-30", "Stray", "Normal"),
                   ("legacy", "long", "2023-01-04", "Stray", "Normal")])
    outs = outcomes([("legacy", "short", "2022-12-12", "Transfer"),
                     ("legacy", "pending", "2023-01-02", "Adoption")])
    known, counts = cohort(ins, outs, "2021-01-01", "2023-01-01", "2023-01-01")
    assert dict(zip(known.animal_id, known.label)) == {"long": 1, "short": 0}
    assert counts["unknown"] == 1


def test_features_and_baseline_ignore_post_intake_data():
    sample = pd.DataFrame([dict(intake_time="2023-07-05", age_days=2555., intake_condition="Injured"),
                           dict(intake_time="2021-01-01", age_days=None, intake_condition=None)])
    changed = sample.assign(label=1, animal_id="A1", outcome_type="Adopted", stay_days=999)
    pd.testing.assert_frame_equal(intake_features(sample), intake_features(changed))
    assert list(baseline_score(changed)) == [2, 0]
    prep = preprocessor().fit(sample)
    assert prep.transform(sample.assign(breed="Never seen")).shape == prep.transform(sample).shape
    assert set(INPUTS).isdisjoint({"label", "stay_days", "animal_id", "outcome_time"})


def test_ap_and_capacity_with_deterministic_ties():
    rows = pd.DataFrame(dict(label=[1, 0, 1, 0, 0, 0], source=["legacy"]*6,
                             animal_id=list("abcdef"), intake_time=["2025-01-01"]*6))
    scores = np.array([.9, .8, .7, .2, .2, .1])
    result = ranking_metrics(rows, scores)
    assert result["selected"] == 2 and result["recall_at_20"] == .5
    assert np.isclose(result["pr_auc_ap"], (1 + 2/3)/2)
    shuffled = rows.sample(frac=1, random_state=1)
    assert ranking_metrics(rows, np.ones(6)) == ranking_metrics(shuffled, np.ones(6))


def test_integer_days_from_shelterbuddy_satisfy_schema_dtype():
    raw = pd.DataFrame(dict(type=["Dog"], animal_id=["123"], outcome_date=["2025-05-20T00:00:00"],
                            outcome_status=["Adopted"], euthanasia_reason=[None],
                            intake_date=["2025-05-08T00:00:00"], days_in_shelter=["12"]), dtype="string")
    frame = clean_new_outcomes(raw)
    assert frame.sys_days_in_shelter.dtype == np.dtype("float64")
