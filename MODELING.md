# Shelter Stay Modeling and Handoff Guide

The model ranks dogs at intake by their risk of staying at the Austin Animal Center for more than 30 days. The evaluation compares the model with a fixed age-and-condition rule under the same watch-list capacity.

## Results for version 1.0.0

The test set covers intakes from January 2024 through March 2025, with follow-up through May 5, 2025. Of 6,591 eligible intake episodes, 6,575 had a known or inferred label. Among those, 1,959 were labeled as long stays, including 314 inferred from open records under the labeling rule described below.

| Method | PR-AUC (average precision) | Recall at top 20% | Long stays found in 1,315 slots |
| --- | ---: | ---: | ---: |
| Age-and-condition rule | 0.2988 | 21.03% | 412 |
| LightGBM selected by FLAML | 0.4692 | 35.12% | 688 |

At the same capacity, LightGBM identified **276 additional long stays** and improved recall by **14.09 percentage points**. Its watch list contained 688 long stays and 627 short stays. Another 1,271 long stays fell outside the list. Recall was lowest for dogs admitted in the second quarter of 2024, when the model identified 139 of 490 long stays (28.37%).

- [Validation and test metrics](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/comparison.csv)
- [Cohort dates and label counts](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/cohorts.csv)
- [Quarterly error breakdown](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/quarterly_errors.csv)
- [Test precision-recall curve](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/test_pr_curve.png)
- [Model version, sample request, and expected score](reports/modeling/80caea93df1c4a08b40aa7ca5367ffc1/model.json)

The model was registered in the local MLflow registry as `shelter-stay-risk`, version `1`, with the tag `semver=1.0.0` and the alias `champion`. After reloading the registered model, the sample request in `model.json` returned a score of approximately `0.161114`.

## Data and labeling

Each row represents one intake episode for one dog. The modeling pipeline builds on commit `1e3d2a3` of `feature/data-ingestion` and reads two cleaned tables:

- `data/interim/intakes_clean.parquet`
- `data/interim/outcomes_clean.parquet`

The cleaned tables contain 101,811 intake records and 101,787 outcome records across both source systems. Both passed Pandera validation. During cleaning, the ShelterBuddy field `sys_days_in_shelter` is cast to `float64` to match the schema under pandas 2.3.3. The historical evaluation uses legacy-system records. Post-migration ShelterBuddy records are reserved for drift analysis.

For each evaluation cutoff, `build_stays(as_of=...)` uses the events available by that date to match intakes to outcomes, exclude non-stay events, and assign labels. This matters for repeat admissions: a later intake can change which outcome belongs to an earlier episode. Rebuilding the cohort at each cutoff keeps both future outcomes and future readmissions out of the historical snapshot.

| Episode status at the cutoff | Label |
| --- | --- |
| Recorded outcome more than 30 days after intake | `1` |
| Recorded outcome at or before 30 days, including exactly 30 days | `0` |
| No matched outcome or subsequent intake, with more than 30 and at most 365 days elapsed | `1` (inferred) |
| Insufficient follow-up, an invalid stay, or an unresolved data gap | Unknown |

Unknown labels are excluded from supervised training and evaluation. All timestamps use Austin local time. `sample_stays.parquet` is useful for inspecting columns and testing interfaces. Reproducing the historical evaluation requires the two cleaned tables or complete snapshots for each cutoff.

## Time-based training and evaluation

| Stage | Intake dates, inclusive | Events available through end of day | Labeled episodes | Purpose |
| --- | --- | --- | ---: | --- |
| Training | 2021-01-01 to 2022-12-31 | 2022-12-31 | 12,434 | Fit preprocessing and candidate models |
| Validation | 2023-01-01 to 2023-12-31 | 2023-12-31 | 4,848 | Select the estimator and hyperparameters using average precision |
| Final fit | 2021-01-01 to 2023-12-31 | 2023-12-31 | 17,483 | Rebuild labels at the later cutoff and refit the selected model |
| Test | 2024-01-01 to 2025-03-31 | 2025-05-05 | 6,575 | Compare the final model and the fixed rule on held-out intakes |

The project proposal specifies the training and test years. This implementation uses the full 2023 calendar year for validation. The final-fit count differs from the sum of the training and validation counts because some earlier episodes gained labels by the later cutoff.

## Intake features and baseline

The model uses eight intake fields: `intake_time`, `age_days`, `intake_type`, `intake_condition`, `sex`, `neutered`, `breed`, and `color`.

Preprocessing extracts the month and day of the week from `intake_time`. It normalizes categorical values to lowercase, groups infrequent categories during fitting, and applies one-hot encoding. The encoder accepts previously unseen categories at prediction time. Missing numeric values use the training median, and missing categorical values receive a separate marker.

An explicit feature list keeps `outcome_time`, `outcome_type`, `next_intake_time`, `stay_days`, and `label_status` out of model inputs. `animal_id` supports episode matching and evaluation. The model also omits `n_prior_intakes` so the serving API can score a request without looking up an animal's intake history.

The fixed baseline assigns one point for each of the following conditions:

- The dog is at least seven years old (`age_days >= 7 * 365`).
- The intake condition is `Sick`, `Injured`, or `Medical`.

A missing value contributes zero points for that condition. The age threshold and health categories were fixed for this experiment. The resulting score ranges from 0 to 2 and is used to rank episodes.

FLAML searches over LightGBM and random forest classifiers using validation average precision. The random seed is `42`, and the default search budget is 120 seconds. A time-limited search can select different configurations on different machines. The MLflow run and `model.json` record the configuration used for the reported results.

## Reproduce the run locally

Run the following PowerShell commands from the repository root with Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh checkout, place the two validated Parquet files in `data/interim/`, or generate them from the public data source:

```powershell
.\.venv\Scripts\python.exe -m src.data.ingest
.\.venv\Scripts\python.exe -m src.data.clean
```

To train the model, register it in a fresh local environment, and open the MLflow UI:

```powershell
.\.venv\Scripts\python.exe -m src.modeling.train --budget 120 --semver 1.0.0 --champion
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/registry.db --port 5000
```

Open <http://127.0.0.1:5000>. Under **Experiments**, inspect the validation and test metrics. Under **Models**, inspect the registered version, `semver` tag, and `champion` alias.

Each training run creates a new registry version. The `--champion` flag assigns or updates the serving alias. When comparing candidates in a shared registry, omit the flag until the team has selected a version using validation results. Reserve the held-out test set for final evaluation.

For a shared deployment, set `MLFLOW_TRACKING_URI` to the team's tracking server before training. The API container must also be able to reach the registry and its model artifacts.

## Evaluation artifacts

Each run writes results to `reports/modeling/<run_id>/`. MLflow also stores the search log and evaluation artifacts.

| File | Contents |
| --- | --- |
| `cohorts.csv` | Intake windows, label cutoffs, eligible episodes, known and unknown label counts, and positive counts |
| `comparison.csv` | Baseline and FLAML metrics for the validation and test sets |
| `test_pr_curve.png` | Precision-recall curve for the held-out test set |
| `quarterly_errors.csv` | Long stays identified, long stays missed, and false positives by intake quarter |
| `test_scores.parquet` | Episode keys, labels, label status, model risk scores, and baseline scores |
| `model.json` | Model URI, registry version, selected configuration, sample request, and expected score |

**PR-AUC** is reported as scikit-learn's average precision (AP).

**Recall at top 20%** measures the share of all labeled long stays captured within a fixed watch-list capacity. For a cohort of `N` labeled episodes, each method ranks the same episodes and selects the first `ceil(0.20 * N)`. A deterministic hash of the episode key breaks score ties. On the test set, the capacity was 1,315 and the recall denominator was 1,959 long stays.

The quarterly report breaks down the same overall list by intake quarter. The share selected can therefore vary by quarter. A daily watch list uses a separate ranking within each day and should be evaluated at its own daily capacity.

## Deployment and monitoring handoff

### Load and score the model

The MLflow model includes the fitted preprocessing pipeline. It accepts one or more rows using the cleaned intake field names and units. `intake_time` is a required local ISO timestamp string, `age_days` is numeric, and `neutered` is boolean. The remaining fields are strings.

The model returns one score per input row, in input order. Scores range from 0 to 1 and can be exposed by the API as `risk_score`. They are intended for ranking and have not been calibrated as probabilities.

```python
import mlflow
import pandas as pd

# Use the shared tracking URI when running in the API container.
mlflow.set_tracking_uri("sqlite:///mlruns/registry.db")
model = mlflow.pyfunc.load_model("models:/shelter-stay-risk@champion")

request = pd.DataFrame([{
    "intake_time": "2024-02-01T10:30:00",
    "age_days": 2555.0,
    "intake_type": "Stray",
    "intake_condition": "Injured",
    "sex": "Male",
    "neutered": True,
    "breed": "Mixed Breed",
    "color": "Black",
}])

risk_score = float(model.predict(request)[0])
```

The separate handoff archive, `shelter-stay-risk-1.0.0.zip`, contains the MLflow model, preprocessing code, and dependency list. To score on another machine, extract the archive, install its `requirements.txt`, and pass the extracted directory to `mlflow.pyfunc.load_model()`. To verify the deployment against the registered model, use the exact `sample_request` and `sample_score` from `model.json`.

### Monitor predictions

Use `test_scores.parquet` as the offline reference. Preserve the episode key (`source`, `animal_id`, `intake_time`) when logging predictions so later outcomes can be matched to the correct admission. Deployment checks should cover per-record agreement with the reference scores, daily watch-list capacity, and performance after the ShelterBuddy migration as follow-up labels become available.
