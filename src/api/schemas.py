"""Request and response models for the scoring API.

The input fields are the eight intake fields the model was trained on (see src/modeling/features.py)
plus the episode key (source, animal_id, intake_time) that monitoring needs to match a prediction to
its outcome later. Value checks reuse the limits from the Pandera contract in src/data/schemas.py,
so a record the data pipeline would reject is also rejected here, with a 422 instead of a bad score.
"""
from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data.schemas import FIRST_DATE, MAX_AGE_DAYS, SEXES

AUSTIN = ZoneInfo("America/Chicago")
MAX_BATCH = 10_000


class IntakeRecord(BaseModel):
    """One dog intake, using the cleaned field names and units from the data pipeline."""

    # extra="forbid": a typo or an outcome field such as `label` or `stay_days` fails loudly.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, json_schema_extra={"example": {
        "source": "new", "animal_id": "7022", "intake_time": "2025-06-02T10:30:00",
        "age_days": 2555, "intake_type": "Stray", "intake_condition": "Injured",
        "sex": "Male", "neutered": True, "breed": "Labrador Retriever", "color": "Black"}})

    source: Literal["legacy", "new"] = "new"
    animal_id: str = Field(min_length=1, max_length=64)
    intake_time: datetime
    age_days: float | None = Field(default=None, ge=0, le=MAX_AGE_DAYS, allow_inf_nan=False)
    intake_type: str | None = Field(default=None, max_length=100)
    intake_condition: str | None = Field(default=None, max_length=100)
    sex: str | None = None
    neutered: bool | None = None
    breed: str | None = Field(default=None, max_length=200)
    color: str | None = Field(default=None, max_length=100)

    @field_validator("intake_time")
    @classmethod
    def local_and_in_range(cls, value: datetime) -> datetime:
        # The model was trained on naive Austin local time. Convert offsets instead of guessing.
        if value.tzinfo is not None:
            value = value.astimezone(AUSTIN).replace(tzinfo=None)
        upper = datetime.now(AUSTIN).replace(tzinfo=None) + timedelta(days=1)
        if not FIRST_DATE.to_pydatetime() <= value <= upper:
            raise ValueError(f"intake_time must be between {FIRST_DATE.date()} and tomorrow")
        return value

    @field_validator("sex")
    @classmethod
    def known_sex(cls, value: str | None) -> str | None:
        if value is not None and value not in SEXES:
            raise ValueError(f"sex must be one of {SEXES}")
        return value

    @field_validator("intake_type", "intake_condition", "breed", "color")
    @classmethod
    def blank_is_missing(cls, value: str | None) -> str | None:
        return value or None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intakes: list[IntakeRecord] = Field(min_length=1, max_length=MAX_BATCH)


class WatchListRequest(BaseModel):
    """All intakes for one calendar day; the top 20% by risk go on that day's watch list."""

    model_config = ConfigDict(extra="forbid")
    date: date
    intakes: list[IntakeRecord] = Field(min_length=1, max_length=MAX_BATCH)

    @model_validator(mode="after")
    def same_day_unique_keys(self):
        wrong_day = [r.animal_id for r in self.intakes if r.intake_time.date() != self.date]
        if wrong_day:
            raise ValueError(f"intakes outside {self.date}: {wrong_day[:5]}")
        keys = [(r.source, r.animal_id, r.intake_time) for r in self.intakes]
        if len(set(keys)) != len(keys):
            raise ValueError("each (source, animal_id, intake_time) may appear only once")
        return self


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_uri: str
    name: str | None = None
    version: str | None = None
    semver: str | None = None
    run_id: str | None = None
    loaded_at: datetime


class Prediction(BaseModel):
    source: str
    animal_id: str
    intake_time: datetime
    risk_score: float = Field(description="Ranking score in [0, 1]; not a calibrated probability")


class PredictResponse(Prediction):
    model_version: str | None
    request_id: str


class BatchResponse(BaseModel):
    model_version: str | None
    request_id: str
    predictions: list[Prediction]


class WatchListEntry(Prediction):
    rank: int
    on_watch_list: bool


class WatchListResponse(BaseModel):
    date: date
    model_version: str | None
    request_id: str
    n_intakes: int
    capacity: int = Field(description="ceil(0.2 * n_intakes), the same rule used in evaluation")
    ranked: list[WatchListEntry]
