"""Shared contract for batch training and API scoring (naive Austin local time)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

CATEGORIES = ["intake_type", "intake_condition", "sex", "neutered", "breed", "color"]
INPUTS = ["intake_time", "age_days", *CATEGORIES]
NUMERIC = ["age_days", "month", "weekday"]


def intake_features(records: pd.DataFrame) -> pd.DataFrame:
    # Construct new columns explicitly. A's label and episode metadata cannot enter X.
    times = pd.to_datetime(records["intake_time"], format="mixed", errors="raise")
    if times.isna().any():
        raise ValueError("intake_time is required for each episode")
    raw = records.reindex(columns=INPUTS)
    data = pd.DataFrame(index=raw.index)
    data["age_days"] = pd.to_numeric(raw["age_days"], errors="raise").astype(float)
    data["month"] = times.dt.month
    data["weekday"] = times.dt.dayofweek
    for name in CATEGORIES:
        values = raw[name].astype("string").str.strip().str.lower()
        data[name] = values.replace("", pd.NA).fillna("__missing__").astype(str)
    return data


def preprocessor():
    encode = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORIES),
    ])
    return make_pipeline(FunctionTransformer(intake_features), encode)


def baseline_score(records):
    """Predeclared ordinal rule: age >= 7 years +1, sick/injured/medical +1."""
    data = intake_features(records)
    senior = data["age_days"].ge(7 * 365)
    poor_health = data["intake_condition"].isin(["sick", "injured", "medical"])
    return senior.astype(int) + poor_health.astype(int)
