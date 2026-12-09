# RiskLens: who should the collections team call this month?

**Live demo:** https://risklens-decision.streamlit.app

RiskLens scores a credit card account with the probability that the customer misses next month's payment and recommends **call** or **no call**, so a collections team can phone the right customers early. It is a tested FastAPI service with a Streamlit demo and a Docker image, trained on a public dataset. Independent capstone project, AMIT Course 4 (Independent Project 11).

## In plain words

Every month a collections team can only phone some customers. RiskLens looks at an account's last three months (credit limit, whether bills were paid on time, balances and payments) and gives the chance that the next payment will be missed. If that chance is 14% or more, it suggests a call. The 14% line was picked so that, on past data, the total cost is lowest when missing a defaulter is assumed to cost six times as much as an unnecessary call. On 6,000 accounts the model had never seen, this caught 82% of the customers who defaulted, and the cost was 3,644 units against 4,673 for calling everyone and 7,962 for calling no one. Two out of three calls still go to customers who would have paid. The tool supports an agent's decision; it does not approve, refuse or price credit.

## Problem

The decision, the target, the costs and the rules were written in [SCOPING.md](SCOPING.md) before any model was trained.

- **Decision:** which accounts the collections team calls before the next payment is due.
- **Target:** `default_next_month` (1 = the October 2005 payment was missed).
- **Costs (assumed):** a missed default costs 6 units, an unnecessary call costs 1. A business owner would have to confirm the ratio; the threshold for other ratios is reported below.

## Data

- **Source:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), dataset 350, DOI 10.24432/C55S3H, I-Cheng Yeh. 30,000 card accounts in Taiwan, April to September 2005; 6,636 (22.12%) defaulted.
- **Licence:** CC BY 4.0.
- **Download:** `python -m src.get_data` fetches the official zip and checks the SHA-256 of the `.xls` inside (`30c6be3a…0933`, in `config.toml`). The raw file is not committed.
- **Audit:** [notebooks/data_audit.ipynb](notebooks/data_audit.ipynb): no missing values, `ID` is a row number, 35 repeated rows kept, status codes -2 and 0 present but undocumented.
- **Inputs used:** credit limit plus repayment status, statement balance and amount paid for the three most recent months (10 inputs), and three features derived inside the pipeline: utilisation, payment ratio and months late ([src/features.py](src/features.py)).
- **Not used:** `SEX`, `EDUCATION`, `MARRIAGE` and `AGE` (personal attributes should not decide who gets a call) and months 4 to 6 (to keep the form short; the cost of that is measured below).

## Approach

- Stratified 80/20 train/test split (`random_state` 42): 24,000 training and 6,000 test accounts. The test part is scored once, at the end.
- One `StratifiedKFold(5, shuffle=True, random_state=42)` shared by the baseline and every candidate. Scaling, encoding and the derived features sit inside one scikit-learn pipeline, so each fold learns them from its own training part.
- **Baseline:** `DummyClassifier(strategy="prior")`. **Candidates:** logistic regression, random forest, histogram gradient boosting. Settings are in `config.toml`.
- **Metric:** PR-AUC, because only 22% of accounts default and accuracy would reward a model that never predicts default. ROC-AUC is shown next to it.
- **Selection rule** (written before the results, [SCOPING.md](SCOPING.md)): keep logistic regression unless a tree model's mean CV PR-AUC beats it by more than one standard deviation of logistic regression's folds.
- **Threshold:** from out-of-fold probabilities on the training part only, the threshold between 0.05 and 0.95 with the lowest cost (6 × missed defaults + 1 × unnecessary calls).
- Every run is tracked in MLflow (local SQLite store): the four cross-validated models, a six-month ablation and the final model.

## Results against the baseline

Cross-validation, training part, same five folds ([reports/metrics.json](reports/metrics.json)):

| Model | PR-AUC (mean ± std) | ROC-AUC (mean ± std) |
|---|---|---|
| Baseline, prior | 0.2212 ± 0.0001 | 0.5000 ± 0.0000 |
| Logistic regression | 0.5358 ± 0.0131 | 0.7713 ± 0.0037 |
| **Random forest (chosen)** | **0.5524 ± 0.0100** | **0.7798 ± 0.0054** |
| Histogram gradient boosting | 0.5470 ± 0.0096 | 0.7719 ± 0.0063 |

The bar set by the rule was 0.5358 + 0.0131 = 0.5489. The random forest cleared it and gradient boosting did not, so the random forest was chosen.

![Cross-validated PR-AUC](docs/figures/cv_pr_auc.png)

**Threshold.** The lowest out-of-fold cost on the training part is at **0.14** ([reports/threshold_costs.csv](reports/threshold_costs.csv)). The same rule gives 0.27 if a missed default costs 3 units and 0.09 if it costs 10.

![Out-of-fold cost by threshold](docs/figures/threshold_cost.png)

**Test set, used once** (6,000 accounts, 1,327 defaults):

| Policy | Calls | Precision | Recall | TP | FP | FN | TN | Cost |
|---|---|---|---|---|---|---|---|---|
| Random forest at 0.5 | 717 | 0.6541 | 0.3534 | 469 | 248 | 858 | 4,425 | 5,396 |
| **Random forest at 0.14** | 3,326 | 0.3283 | 0.8229 | 1,092 | 2,234 | 235 | 2,439 | **3,644** |
| Baseline: call everyone (prior, threshold 0.22) | 6,000 | 0.2212 | 1.0000 | 1,327 | 4,673 | 0 | 0 | 4,673 |
| Baseline at 0.5: call no one | 0 | 0 | 0 | 0 | 0 | 1,327 | 4,673 | 7,962 |

Test PR-AUC 0.5396 (baseline 0.2212), ROC-AUC 0.7746. Bootstrap 95% intervals on the test set (1,000 resamples): PR-AUC 0.5103 to 0.5694; cost saved against calling everyone 827 to 1,238 units (1,029 observed). Running `python -m src.train` twice gives the same `metrics.json` and the same model file.

MLflow, the six runs compared ([docs/mlflow_compare.png](docs/mlflow_compare.png)):

![MLflow comparison of six runs](docs/mlflow_compare.png)

## Example accounts

The three accounts in [src/examples.py](src/examples.py) give the same probability everywhere (the demo shows it as a percentage with two decimals):

| Account | Local API | Docker container | Public demo | Action |
|---|---|---|---|---|
| `steady_payer`: limit 300,000, paid in full for 3 months | 0.0311 | 0.0311 | 3.11% | no call |
| `near_limit`: limit 50,000, revolving, balance about 45,000 | 0.1437 | 0.1437 | 14.37% | call |
| `two_months_late`: limit 50,000, two months late twice, nothing paid last month | 0.6063 | 0.6063 | 60.63% | call |

## How to run

Python 3.11 is required; the versions in `requirements.txt` were tested with it. Run every command from the repository root.

```bash
git clone https://github.com/mohamed5523/risklens-decision-service.git
cd risklens-decision-service
```

| | Create the environment | Activate it |
|---|---|---|
| Windows, PowerShell | `py -3.11 -m venv .venv` | `.venv\Scripts\Activate.ps1` (or `.venv\Scripts\activate.bat` in Command Prompt) |
| macOS | `python3.11 -m venv .venv` | `source .venv/bin/activate` |
| Linux | `python3.11 -m venv .venv` | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python -m src.get_data
python -m src.train
python -m pytest
```

If the download is blocked on your network, download the zip from the UCI page by hand and run `python -m src.get_data --zip path/to/default+of+credit+card+clients.zip`; the SHA-256 check is the same.

`src.train` takes about two minutes. It prints the CV table, the chosen model, the threshold and the test report, then writes `models/risklens.joblib`, `reports/metrics.json` and `reports/threshold_costs.csv` and logs six MLflow runs. The first run also prints MLflow's database setup messages.

**MLflow and the best run.** Start the UI and open http://127.0.0.1:5000, select the experiment `risklens`, tick the runs and press **Compare** (on macOS use `--port 5001` if 5000 is busy). `load_best.py` loads the model of the candidate run with the highest CV PR-AUC and scores the three example accounts.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
python load_best.py
```

**Figures.** `python -m src.figures` redraws the two charts above from `reports/`.

**API.**

```bash
python -m uvicorn app.main:app --port 8000
```

http://127.0.0.1:8000/health returns `{"status":"ok","model":"random_forest"}`; http://127.0.0.1:8000/docs has the schema and an example. Every prediction is appended to `logs/predictions.jsonl` ([sample](docs/prediction_log_sample.jsonl)).

**Demo.** In a second terminal with the environment active:

```bash
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501, fill in the form and press **Predict**. The probability and the recommended action are shown as two separate items. The sidebar switch sends the same account to the API at http://localhost:8000 instead of the local model; if the API is stopped or rejects the input, the page says so in a sentence.

**Docker.** Stop the local uvicorn first (both use port 8000).

```bash
docker build -t risklens-api .
docker run -d --name risklens-api -p 8000:8000 risklens-api
curl http://localhost:8000/health
docker run --rm risklens-api whoami
docker rm -f risklens-api
```

`whoami` prints `appuser`. On Windows PowerShell type `curl.exe`. On my machine port 8000 is already used by another service, so the check below was run with `-p 8080:8000`; the container still listens on 8000 inside, and with a free port 8000 the commands work exactly as written.

![Docker container serving the API as appuser](docs/docker_running.png)

**Drift check.** `python -m monitoring.drift_check` (details in [MONITORING.md](MONITORING.md)).

## API rules

`POST /predict` takes exactly these ten fields; anything else returns 422 naming the field.

| Field | Type | Allowed | Why |
|---|---|---|---|
| `credit_limit` | integer | 10,000 to 1,000,000 | training range |
| `status_1`, `status_2`, `status_3` | text | `no_balance`, `paid_in_full`, `revolving`, `late_1_month` … `late_8_months` | the 11 status codes seen in training (-2 to 8) |
| `bill_1` | integer | -170,000 to 970,000 | training range rounded outward to 10,000 (negative = account in credit) |
| `bill_2` | integer | -70,000 to 990,000 | same rule |
| `bill_3` | integer | -70,000 to 860,000 | same rule |
| `paid_1` | integer | 0 to 880,000 | same rule |
| `paid_2` | integer | 0 to 1,220,000 | same rule |
| `paid_3` | integer | 0 to 900,000 | same rule |

Types are strict, so `"50000"` sent as text is rejected rather than converted. The response is `{"probability": 0..1, "decision": "call" | "no call", "threshold": 0.14}`. The demo form uses the same limits, read from `[limits]` in `config.toml`, and `tests/test_schemas.py` fails if the API and the config disagree.

![Swagger: unknown category and extra field rejected](docs/swagger_422.png)

## Tests

`python -m pytest -v` runs 56 tests in a few seconds:

- 15 feature tests: utilisation, payment ratio and months late at zero, negative, missing and boundary values, the status mapping and the column order;
- 8 data tests: column mapping, the loaded split, and validation rejecting a missing column, a missing value, an unknown status, a non-binary target and a zero limit;
- 7 model tests: probabilities have the right shape, lie in 0 to 1 and sum to 1; the model beats the baseline on the test split; the selection and threshold rules;
- 16 API tests: health, the three examples, 422 for a wrong type, an out-of-range value, an unknown category, a missing field and an extra field (status and field location asserted), negative values, the prediction log, an invalid request never reaching the model, and one prediction in under a second;
- 10 schema tests: limits equal to `config.toml`, status words, field order and required fields.

![pytest output](docs/pytest.png)

## Monitoring

[MONITORING.md](MONITORING.md) covers what to watch at service, data and model level, the prediction log format, the drift check output (the shifted `bill_1` is flagged DRIFT, the other six inputs OK) and the retraining checklist with comparison, MLflow logging, human review and rollback.

## Model defense

[MODEL_DEFENSE.md](MODEL_DEFENSE.md) answers why this metric, better than what, how sure, what was sacrificed and where the model fails, with a link for every number. Slides: [docs/risklens_defense.pdf](docs/risklens_defense.pdf). Walkthrough (6 min 37 s, captions, no audio): [docs/risklens_walkthrough.mp4](docs/risklens_walkthrough.mp4), showing the slides, the running demo, the API's 422 responses, the container, the tests and MLflow.

## Limitations

1. **Old, foreign data.** Accounts from Taiwan in 2005. The results show the method works on this dataset; they say nothing about customers today or elsewhere.
2. **Random split, no time order.** There is no date column, so the test set comes from the same months as the training set. Performance on future months is untested.
3. **Assumed costs.** The 6:1 ratio is an assumption; at 3:1 the threshold would be 0.27, at 10:1 it would be 0.09, and the call list changes a lot.
4. **No capacity limit.** At 0.14 the model recommends calling 55% of accounts. A team that can only make a fixed number of calls would need a top-k list instead of a threshold.
5. **Weak on revolving accounts.** Among test accounts whose latest status is "revolving", only 58% of defaulters were caught (161 of 380 missed), against 99% for accounts already late ([reports/metrics.json](reports/metrics.json), `by_latest_status`).
6. **Risk, not cause.** The model ranks risk from past behaviour. It does not say why a customer will default or whether a call will help; no action success rate was measured.
7. **Undocumented codes.** The meaning of status codes -2 and 0 is an assumption.
8. **Beginner-level monitoring.** The drift check runs on a simulated shift, not live traffic, and there is no automated monitoring platform.
9. **Free hosting.** The public demo can sleep and runs on shared hardware; it is a demo, not a production service. Never enter real customer data.

## Next steps

- Add a call-capacity mode (top k accounts per month) next to the cost threshold.
- Look at revolving accounts separately, for example with balance trends over all six months.
- Calibrate the probabilities and report a reliability curve before using them as percentages.
- Evaluate on a later time period if a dataset with dates becomes available.

## AI assistance

An AI assistant was used to draft code, tests and documentation, to review the API schema and the Dockerfile, and to assemble the captioned walkthrough video from the slides and screen recordings. Nothing was kept without being run and checked:

- Every command in this README was run from a fresh clone in a new Python 3.11 environment on Linux (the data step with `--zip`, because that machine cannot reach UCI). On Windows the Docker commands were run with Docker Desktop, and `python -m src.get_data` was run inside the image: it reached UCI and received 3.9 of the 5.5 MB before that network dropped the connection. The same zip, downloaded from the UCI page in a browser, passes the SHA-256 check.
- Every number here was compared with `reports/metrics.json`, `reports/threshold_costs.csv`, the MLflow UI or the command output it comes from.
- No keys, passwords or customer data were shared with the assistant; the dataset is public.

What was changed or rejected after review:

| Finding | Decision |
|---|---|
| Pydantic's default mode turns `"50000"` sent as text into a number, so a wrong type would pass | Strict types on the request schema; a test sends a number as text and expects 422 |
| The first example called "low risk" scored 0.153, above the 0.14 threshold | Rejected the label; the examples were re-picked from their real probabilities and renamed |
| The demo showed 60.6% while the API returned 0.6063 | Changed the demo to two decimals so both show the same value |
| The saved random forest was 15.6 MB | Saved with joblib compression (5.5 MB); predictions unchanged |
| A Docker build failed on a PyPI read timeout | Added a longer pip timeout and retries in the Dockerfile |
| The data download failed on a slow connection, first with a timeout, then with a dropped connection | `src/get_data.py` now waits longer and retries after a timeout or a dropped connection |
| MLflow 2.19 cannot open its SQLite store with SQLAlchemy 2.1 | Pinned `sqlalchemy==2.0.36` |

## Repository layout

```text
src/            config, get_data, data, features, evaluate, train, predict, examples, figures
app/            FastAPI app and Pydantic schemas
tests/          pytest suite (56 tests)
monitoring/     drift_check.py
notebooks/      data_audit.ipynb
models/         risklens.joblib (the model the API, the image and the demo serve)
reports/        metrics.json, threshold_costs.csv
docs/           figures, screenshots, prediction log sample, slides
data/raw/       downloaded data (not committed)
```

No secrets, raw data, `mlflow.db`, `mlruns/`, logs or caches are committed.
