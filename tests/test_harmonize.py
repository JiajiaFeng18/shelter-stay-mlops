"""Unit tests for mapping new-system values onto the legacy vocabulary (run with: pytest -q)."""
import pandas as pd
import pytest

from src.data.harmonize import MODEL_INPUTS, coverage, harmonize, mapping_table, similarity, suggestions


def vocab():
    return {
        "intake_type": pd.Series({"Stray": 500, "Owner Surrender": 200, "Public Assist": 50}),
        "intake_condition": pd.Series({"Normal": 600, "Neonatal": 20, "Medical": 15}),
        "breed": pd.Series({"Pit Bull Mix": 300, "Pit Bull": 90, "Labrador Retriever": 12,
                            "Labrador Retriever Mix": 250, "Beagle": 30}),
        "color": pd.Series({"Black": 100, "Tricolor": 40, "Gray": 20, "Black/Brown": 30}),
    }


def frame(**cols):
    n = len(next(iter(cols.values())))
    base = {"source": ["new"] * n, "intake_type": ["Stray"] * n, "intake_condition": ["Normal"] * n,
            "breed": ["Beagle"] * n, "color": ["Black"] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_explicit_rules_are_applied():
    out = harmonize(frame(intake_type=["ACO - Impound", "Returns"], color=["Tri Color", "Grey"]), vocab())
    assert out["intake_type"].tolist() == ["Stray", "Owner Surrender"]
    assert out["color"].tolist() == ["Tricolor", "Gray"]


def test_case_insensitive_match():
    out = harmonize(frame(intake_condition=["MEDICAL", "neonate"]), vocab())
    assert out["intake_condition"].tolist() == ["Medical", "neonate"]   # "neonate" has no rule (case differs)


def test_breed_picks_the_more_frequent_legacy_form():
    out = harmonize(frame(breed=["American Pit Bull Terrier", "Labrador Retriever", "Beagle"]), vocab())
    assert out["breed"].tolist() == ["Pit Bull Mix", "Labrador Retriever Mix", "Beagle"]


def test_unknown_values_and_missing_are_left_alone():
    out = harmonize(frame(breed=["Xoloitzcuintli", None]), vocab())
    assert out["breed"].iloc[0] == "Xoloitzcuintli"
    assert pd.isna(out["breed"].iloc[1])


def test_legacy_rows_are_never_changed():
    df = frame(intake_type=["ACO - Impound"]).assign(source=["legacy"])
    assert harmonize(df, vocab())["intake_type"].iloc[0] == "ACO - Impound"


def test_coverage_counts_missing_as_not_recognised():
    df = frame(intake_type=["Stray", "ACO - Impound"], intake_condition=["Normal", None])
    cov = coverage(df, vocab())
    assert cov["intake_type"] == 0.5 and cov["intake_condition"] == 0.5


def test_similarity_ignores_word_order_punctuation_and_mix():
    assert similarity("Poodle - Miniature", "Miniature Poodle Mix") == 1.0
    assert similarity("Black Brown", "Black/Brown") == 1.0
    assert similarity("Doberman Pinscher", "Doberman Pinsch Mix") > similarity("Doberman Pinscher", "Beagle Mix")


def test_model_inputs_match_the_modeling_contract():
    pytest.importorskip("sklearn")
    from src.modeling.features import INPUTS
    assert MODEL_INPUTS == INPUTS


def test_two_tone_color_uses_legacy_slash_format():
    out = harmonize(frame(color=["Black Brown", "Red Merle"]), vocab())
    assert out["color"].tolist() == ["Black/Brown", "Red Merle"]   # no legacy "Red/Merle": left alone


def test_reports_work_when_everything_is_recognised():
    df = frame(intake_type=["Stray"])
    table = mapping_table(df, harmonize(df, vocab()), vocab())
    assert table["recognised"].all()
    assert suggestions(table, vocab()).empty
