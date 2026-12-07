# Data Pipeline Guide

The data pipeline turns the City of Austin's public shelter records into one labelled row per dog intake episode, validates every table against a Pandera contract, and maps post-migration records onto the vocabulary the model was trained on. It runs as one Prefect flow and feeds the modeling ([MODELING.md](MODELING.md)), serving ([DEPLOYMENT.md](DEPLOYMENT.md)) and monitoring ([MONITORING.md](MONITORING.md)) steps.

```
Socrata API ──▶ ingest ──▶ clean ──▶ label ──▶ harmonize ──▶ (train)
 4 datasets     data/raw    data/interim   data/processed     reports/data
                parquet     + Pandera      + Pandera          mapping tables
```

## Run it

Use Python 3.12. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                # data, Prefect and training dependencies
python -m flows.data_flow                      # ingest -> clean -> label -> harmonize
python -m flows.data_flow --train --semver 1.0.0 --champion   # ... then train and register
pytest -q tests/test_label.py tests/test_schemas.py tests/test_harmonize.py
```

`--skip-download` reuses `data/raw`, `--as-of YYYY-MM-DD` builds labels from what was known on that date, and `--serve` runs the data steps every day at 06:00. Start `prefect server start` in another terminal to follow runs at <http://127.0.0.1:4200>. Each step can also run alone with `python -m src.data.<ingest|clean|label|harmonize>`.

`data/` is not committed. Every output can be regenerated from the public source; `data/raw/manifest.json` records when each file was downloaded and how many rows it had.

## Sources

| File | Dataset ID | Contents |
| --- | --- | --- |
| `legacy_intakes` | [`wter-evkm`](https://data.austintexas.gov/d/wter-evkm) | Intakes in the legacy system, 2013-10-01 to 2025-05-05 |
| `legacy_outcomes` | [`9t4d-g238`](https://data.austintexas.gov/d/9t4d-g238) | Outcomes in the legacy system |
| `new_intakes` | [`pyqf-r2dc`](https://data.austintexas.gov/d/pyqf-r2dc) | Intakes in ShelterBuddy, from 2025-05-05, refreshed hourly |
| `new_outcomes` | [`gsvs-ypi7`](https://data.austintexas.gov/d/gsvs-ypi7) | Outcomes in ShelterBuddy; also carries `intake_date` and `days_in_shelter` |

`src/data/ingest.py` pages through each dataset with a fixed order (`$order=:id`), retries network errors and stores every column as text. Set `SOCRATA_APP_TOKEN` to avoid rate limits.

## Cleaning: one schema for two systems

The shelter changed systems on 2025-05-05. The two systems use different column names, ID formats and age formats, so `src/data/clean.py` keeps dogs only and maps both onto one set of columns.

| Column | Legacy source | ShelterBuddy source |
| --- | --- | --- |
| `animal_id` | `animal_id` (e.g. `A521520`) | `animal_id` (e.g. `7022`) |
| `intake_time` | `datetime` | `source_date` |
| `intake_type` | `intake_type` | `source_name` |
| `intake_condition` | `intake_condition` | `intake_health_condition` |
| `sex`, `neutered` | split from `sex_upon_intake` ("Neutered Male") | `sex`, `ispreviouslyspayedneutered` |
| `age_days` | parsed from `age_upon_intake` ("7 years" = 2,555 days) | intake date minus `date_of_birth` |
| `breed`, `color` | `breed`, `color` | `primary_breed`, `primary_color` |
| `outcome_time`, `outcome_type` | `datetime`, `outcome_type` | `outcome_date`, `outcome_status` |

Timestamps keep the local wall-clock time and drop any UTC offset. Negative ages and ages that cannot be parsed become missing. Exact duplicate events are removed (22 legacy intakes and 13 legacy outcomes in the November 2026 run).

Animal IDs are not shared between the systems, so legacy and ShelterBuddy records are never matched to each other.

## Matching and labels

`src/data/label.py` builds one row per intake episode. Within each system, an intake of a dog is matched to that dog's first outcome at or after the intake and before its next intake; an outcome after the next intake belongs to the later episode.

Labels are evaluated as of a cutoff, using only intakes and outcomes recorded by then (`build_stays(as_of=...)`). The legacy system's data ends at the migration, so its cutoff is never later than 2025-05-05.

| Status | Rule | Label |
| --- | --- | --- |
| `observed` | Outcome recorded | `1` if the stay was longer than 30 days, else `0` |
| `in_shelter_over_30` | No outcome, no later intake, 30 to 365 days since intake | `1` |
| `pending` | No outcome, 30 days not yet reached | Unknown, backfilled later |
| `no_outcome_record` | No outcome but a later intake, or no outcome for over a year | Unknown (data gap) |

Intakes that are not shelter stays are removed: intake type `Euthanasia Request` or `Wildlife`, intake condition `Dead`, and outcomes starting with `DOA` or `Disposal` (367 episodes in the November 2026 run).

### Results (data as of 2026-11-27)

| Check | Result |
| --- | --- |
| Intake episodes after exclusions | 101,353 (94,307 legacy, 7,046 ShelterBuddy) |
| Matched to an outcome | 100,029 (98.7%) |
| Long stay inferred from an open record | 649 |
| Pending / data gap | 369 / 306 |
| ShelterBuddy cross-check: our stay length within 1 day of `days_in_shelter` | 100% of 6,515 matched stays |

The share of long stays has risen over time: about 12% of labelled intakes each year from 2013 to 2017, 18% in 2020 and 2021, 22% in 2022, 32% in 2023 and 30% in 2024. This shift in the label distribution is why training, validation and test cohorts are split by intake date ([MODELING.md](MODELING.md)).

Test intakes stop on 2025-03-31: a dog admitted in April 2025 could still be in the shelter at the migration, and its outcome would be recorded under a new ShelterBuddy ID that cannot be matched.

## Data contract

`src/data/schemas.py` defines Pandera schemas for `intakes_clean`, `outcomes_clean` and `stays_labeled`. `clean.py` and `label.py` validate before saving and stop with a list of every failing check, so a broken download or changed upstream format never reaches training. The contract checks:

- allowed values (`source`, `sex`, `label_status`, `label` in {0, 1})
- ranges (age 0 to 30 years, stay 0 to 10 years, dates between 2013-10-01 and today)
- uniqueness of (`source`, `animal_id`, `intake_time`)
- consistency: a label exists only for `observed` and `in_shelter_over_30`, and an observed label equals `stay_days > 30`
- no unexpected columns

The API reuses the same limits for its request schema ([DEPLOYMENT.md](DEPLOYMENT.md)).

## Mapping ShelterBuddy values onto the training vocabulary

The model was trained on legacy intakes and ignores category values it has not seen. ShelterBuddy names many values differently ("ACO - Impound" for a stray, "American Pit Bull Terrier" for "Pit Bull Mix"), so without mapping those features are lost for every post-migration dog.

`src/data/harmonize.py` builds the training vocabulary from legacy intakes in 2021–2023, keeping values seen at least 10 times (the encoder's `min_frequency`), and maps ShelterBuddy values onto it:

1. explicit rules in `MAPPING_RULES`, each with its basis
2. case-insensitive matching
3. for breeds, "X" or "X Mix", whichever is more common in the legacy data
4. for colors, "Black Brown" to "Black/Brown"

Rules were chosen from `reports/data/mapping_suggestions.csv`, which lists the closest legacy spellings for each value still not recognised. Many legacy breed names are truncated ("Anatol Shepherd", "Doberman Pinsch", "Rhod Ridgeback"). Generic values with no legacy equivalent ("Mixed Breed", "Shepherd", "Terrier") and intake types the training data does not contain ("Shelter Offspring") are left unmapped rather than guessed.

Share of episodes whose value the model recognises:

| Field | Legacy test set (2024) | ShelterBuddy, raw | ShelterBuddy, mapped |
| --- | ---: | ---: | ---: |
| `intake_type` | 100.0% | 48.1% | 99.3% |
| `breed` | 86.3% | 68.3% | 86.4% |
| `color` | 97.0% | 89.8% | 96.4% |
| `intake_condition` | 99.6% | 16.7% | 17.1% |

After mapping, intake type, breed and color are recognised as often as in the legacy test set. Intake condition cannot be recovered this way: 82.9% of ShelterBuddy intakes leave it empty.

Outputs:

| File | Contents |
| --- | --- |
| `data/processed/migration_set_mapped.parquet` | All ShelterBuddy episodes with mapped values; same format and keys as `scripts/make_migration_set.py`, so `migration_labels.parquet` scores both |
| `reports/data/schema_mapping.csv` | Every ShelterBuddy value, what it maps to, number of episodes, whether the model recognises it, and the basis |
| `reports/data/mapping_coverage.csv` | The coverage table above |
| `reports/data/mapping_suggestions.csv` | Closest legacy values for each value still not recognised |

`bash scripts/monitoring_demo.sh migration` replays both the raw and the mapped post-migration sets through the API, so the monitoring dashboard shows how much of the migration drift the mapping removes.

Rules marked "assumed" (for example "Returns" to "Owner Surrender" and "Agency" to "Public Assist") are our reading of the new category names and should be confirmed with the shelter.

## Limitations and future work

- **Missing intake condition.** ShelterBuddy leaves it empty for most dogs. Either the shelter records it elsewhere or the model should be retrained without relying on it for post-migration intakes.
- **No link between systems.** Dogs in the shelter at the migration got new IDs, so their legacy stays cannot be completed.
- **Mapping maintenance.** New ShelterBuddy values appear over time. `mapping_suggestions.csv` shows new candidates after each run; the mapping could also be applied inside the API before scoring.
- **Retraining on ShelterBuddy data.** Once enough post-migration labels mature, the model can be retrained on the new vocabulary directly.

## Tests

`tests/test_label.py` covers matching, the as-of cutoff (no future outcomes or readmissions leak into a label), cross-system separation and exclusions. `tests/test_schemas.py` corrupts valid tables and checks the contract catches each problem. `tests/test_harmonize.py` covers mapping rules, generic matching, coverage and the reports. All run in CI with the rest of the suite.
