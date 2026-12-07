"""Send a labelled intake file through the deployed API and compute the evaluation metrics.

Works for the clean test set and for any modified copy of it (changed feature values, injected bad
records). Rows the API rejects with 422 are counted and dropped, not silently scored.

    python -m scripts.replay --input data/processed/test_set.parquet --name clean_test \
        --reference reports/modeling/<run_id>/test_scores.parquet --daily

Writes reports/deployment/<name>/metrics.json and scored.parquet (risk score per episode).
Every request carries X-Request-ID "<name>-...", so the prediction log and the monitoring job
(src/monitoring/job.py --tag <name>) can pick out the records of one replay.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.modeling.evaluation import ranking_metrics
from src.modeling.features import INPUTS

KEY = ["source", "animal_id", "intake_time"]
FIELDS = KEY + [c for c in INPUTS if c not in KEY]


def read_rows(path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    rows["intake_time"] = pd.to_datetime(rows["intake_time"])
    return rows.reset_index(drop=True)


def to_payload(rows: pd.DataFrame) -> list[dict]:
    """JSON records with only the fields the API accepts; NaN/NA become null."""
    out = rows.reindex(columns=FIELDS).astype(object)
    out["intake_time"] = rows["intake_time"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out = out.where(out.notna(), None)
    return out.to_dict("records")


def score_batch(client: httpx.Client, records: list[dict], index: list[int], tag: str = "replay"):
    """Score one batch; on 422 drop the offending rows and retry the rest."""
    rejected = {}
    attempt = 0
    while records:
        attempt += 1
        resp = client.post("/predict/batch", json={"intakes": records},
                           headers={"X-Request-ID": f"{tag}-batch{index[0]}-try{attempt}"})
        if resp.status_code == 200:
            body = resp.json()
            return [p["risk_score"] for p in body["predictions"]], index, rejected, body["model_version"]
        if resp.status_code != 422:
            resp.raise_for_status()
        bad = {}
        for err in resp.json()["detail"]:
            loc = err["loc"]
            if len(loc) >= 3 and loc[1] == "intakes":
                bad.setdefault(loc[2], f"{loc[-1]}: {err['msg']}")
        if not bad:
            raise RuntimeError(f"Request rejected: {resp.json()}")
        rejected.update({index[i]: reason for i, reason in bad.items()})
        keep = [i for i in range(len(records)) if i not in bad]
        records, index = [records[i] for i in keep], [index[i] for i in keep]
    return [], [], rejected, None


def daily_recall(client: httpx.Client, rows: pd.DataFrame, tag: str = "replay") -> dict:
    """Call /watchlist once per intake day and measure recall at each day's own 20% capacity."""
    caught = positives = flagged = 0
    for day, group in rows.groupby(rows["intake_time"].dt.date):
        resp = client.post("/watchlist", json={"date": str(day), "intakes": to_payload(group)},
                           headers={"X-Request-ID": f"{tag}-day{day}"})
        resp.raise_for_status()
        on_list = {e["animal_id"] for e in resp.json()["ranked"] if e["on_watch_list"]}
        hit = group["animal_id"].isin(on_list)
        caught += int(group.loc[hit, "label"].sum())
        positives += int(group["label"].sum())
        flagged += int(hit.sum())
    return dict(days=int(rows["intake_time"].dt.date.nunique()), selected=flagged, caught=caught,
                positives=positives, recall=caught / positives if positives else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--name", required=True, help="output folder under reports/deployment/")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--reference", type=Path, help="offline test_scores.parquet to compare against")
    parser.add_argument("--daily", action="store_true", help="also evaluate the daily /watchlist endpoint")
    args = parser.parse_args()

    rows = read_rows(args.input)
    payload = to_payload(rows)
    scores = np.full(len(rows), np.nan)
    rejected, version = {}, None
    with httpx.Client(base_url=args.url, timeout=300) as client:
        for start in range(0, len(rows), args.batch_size):
            idx = list(range(start, min(start + args.batch_size, len(rows))))
            got, kept, bad, ver = score_batch(client, payload[start:idx[-1] + 1], idx, args.name)
            scores[kept] = got
            rejected.update(bad)
            version = ver or version
        model = client.get("/model").json()
        scored = rows.assign(risk_score=scores)
        ok = scored["risk_score"].notna()
        result = dict(input=str(args.input), url=args.url, run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      model=dict(version=model.get("version"), semver=model.get("semver"), run_id=model.get("run_id")),
                      rows=len(rows), scored=int(ok.sum()), rejected=len(rejected),
                      rejection_reasons=pd.Series(rejected, dtype=object).str.split(":").str[0].value_counts().to_dict(),
                      score_mean=float(scored.loc[ok, "risk_score"].mean()),
                      score_quantiles={q: float(scored.loc[ok, "risk_score"].quantile(q)) for q in (.1, .5, .9)})
        if "label" in rows:
            labelled = scored[ok].reset_index(drop=True)
            labelled["label"] = labelled["label"].astype(int)
            result["metrics"] = ranking_metrics(labelled, labelled["risk_score"].to_numpy())
            if args.daily:
                result["daily_watchlist"] = daily_recall(client, labelled, args.name)

    if args.reference:
        ref = pd.read_parquet(args.reference)[KEY + ["risk_score"]].rename(columns={"risk_score": "offline_score"})
        both = scored[ok].merge(ref, on=KEY, how="inner")
        diff = (both["risk_score"] - both["offline_score"]).abs()
        result["vs_offline"] = dict(matched=len(both), max_abs_diff=float(diff.max()),
                                    share_identical=float((diff <= 1e-9).mean()))

    out = Path("reports/deployment") / args.name
    out.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(out / "scored.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
