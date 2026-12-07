"""Point-in-time cohorts and ranking metrics."""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.label import build_stays


def cohort(intakes, outcomes, start, stop, followup_end):
    """Half-open intake window; include all events before followup_end (exclusive)."""
    cutoff = pd.Timestamp(followup_end) - pd.Timedelta(nanoseconds=1)
    stays = build_stays(intakes, outcomes, as_of=cutoff)
    group = stays.loc[stays["intake_time"].ge(start) & stays["intake_time"].lt(stop)]
    known = group.dropna(subset=["label"]).reset_index(drop=True)
    if known["label"].nunique() != 2:
        raise ValueError(f"{start}..{stop} requires positive and negative labelled stays")
    counts = dict(start=start, stop_exclusive=stop, as_of=str(cutoff), eligible=len(group),
                  labelled=len(known), unknown=len(group)-len(known), positives=int(known["label"].sum()))
    return known, counts


def top_indices(rows, scores):
    """Whole-cohort top 20%; stable hashed episode key breaks ties without labels."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per episode")
    keys = rows[["source", "animal_id", "intake_time"]]
    ties = pd.util.hash_pandas_object(keys, index=False).to_numpy()
    return np.lexsort((ties, -scores))[:math.ceil(len(rows) / 5)]


def ranking_metrics(rows, scores):
    selected = top_indices(rows, scores)
    y = rows["label"].to_numpy(dtype=int)
    if not y.sum():
        raise ValueError("Recall requires positive episodes")
    caught = int(y[selected].sum())
    return dict(pr_auc_ap=float(average_precision_score(y, scores)),
                recall_at_20=caught/int(y.sum()), selected=len(selected), caught=caught,
                positives=int(y.sum()), episodes=len(y))
