# Monitoring, drift and retraining

How RiskLens would be watched after release, at a beginner level and without a full MLOps platform. Thresholds are starting points to review once real traffic exists.

## What to watch

| Level | Measure | Alert when | First action |
|---|---|---|---|
| Service | share of `GET /health` checks that return 200 | below 99% in a week | `docker ps`, `docker logs`, restart the container |
| Service | time of one `POST /predict` | above 1 second | check CPU and memory; the model must not be reloaded per request |
| Service | share of 422 responses | above 5% of requests | compare the caller's form with `[limits]` in `config.toml` |
| Data | PSI and KS test per numeric input (below) | DRIFT on any input | confirm the change is real, not a logging or currency error |
| Data | share of each repayment status | a status moves by more than 5 percentage points against training | same as above |
| Model | share of accounts recommended for a call | moves by more than 10 percentage points against the test set (55% at the 0.14 threshold) | check drift first, then the outcome data |
| Model | PR-AUC and total cost on accounts whose outcome is known, every month | PR-AUC below the lower end of the test interval (0.51) or cost above the call-everyone baseline | start the retraining checklist |

## Prediction log

`POST /predict` appends one JSON line per prediction to `logs/predictions.jsonl` (path in `config.toml`). Each line holds only the timestamp in UTC, the ten model inputs and the prediction: no name, ID, account number, phone number or IP address. The dataset itself has none of these.

A sample, written by the API for the three README example accounts, is in [docs/prediction_log_sample.jsonl](docs/prediction_log_sample.jsonl):

```json
{"timestamp": "2026-12-09T16:41:36+00:00", "features": {"credit_limit": 50000, "status_1": "late_2_months", "status_2": "late_2_months", "status_3": "revolving", "bill_1": 48000, "bill_2": 47000, "bill_3": 45000, "paid_1": 0, "paid_2": 1500, "paid_3": 1600}, "probability": 0.6063, "decision": "call"}
```

`logs/` is not committed.

## Drift check

`monitoring/drift_check.py` compares two samples of 12,000 training accounts each. In the second sample, `bill_1` is multiplied by 1.5 on purpose (a simulated rise in balances); every other input is left as it is. For each numeric input it computes:

- PSI with 10 bins whose edges are the reference quantiles, and
- the two-sample Kolmogorov-Smirnov test.

Status is DRIFT when PSI ≥ 0.2 or the KS p-value < 0.01, otherwise OK. Output of `python -m monitoring.drift_check`:

```text
     feature   psi  ks_p_value status
credit_limit 0.002      0.6909     OK
      bill_1 0.072      0.0000  DRIFT
      bill_2 0.001      0.1682     OK
      bill_3 0.001      0.3674     OK
      paid_1 0.002      0.0917     OK
      paid_2 0.001      0.3847     OK
      paid_3 0.004      0.0162     OK
```

Only the shifted input is flagged. Its PSI stays under 0.2 because a 1.5× change moves most balances by less than one quantile bin, while the KS test catches the shift in the whole distribution; using both is why the rule has two parts. The shift is simulated, not observed in real traffic.

## Retraining checklist

A retrain starts only when drift on real requests is confirmed by a person, when the monthly PR-AUC or cost check fails, or at a scheduled review every three months. Nothing is retrained or deployed automatically.

- [ ] **New data:** the new accounts pass `src/data.py` validation (all columns, no missing values, known status codes, binary target, positive limits). Row count, months covered and default rate are written down.
- [ ] **Same method:** `python -m src.train` with the same `config.toml`, folds, selection rule and threshold rule. Any change to the rules is a separate, explained commit made before the run.
- [ ] **Comparison:** the current model and the candidate are scored on the same held-out recent accounts: PR-AUC, recall, precision and total cost at each one's threshold. The candidate is kept only if its cost is lower and it still beats the baseline.
- [ ] **MLflow:** every run of the retrain is logged in the `risklens` experiment, with the data period as a tag, so the comparison can be reopened.
- [ ] **Human review:** a named reviewer from the collections team reads the comparison and 20 sample predictions and approves in writing.
- [ ] **Release:** `models/risklens.joblib` and `reports/metrics.json` are committed under a new tag (for example `v1.1`), and the image is built with the same tag.

### Rollback

Before a release the working version is tagged (`git tag v1.0`, `git push origin v1.0`) and its image kept (`docker build -t risklens-api:v1.0 .`). If the new model does worse:

1. `git checkout v1.0 -- models/risklens.joblib reports/metrics.json`, commit and push; the Streamlit app picks it up after a reboot.
2. Run the previous image: `docker run -d -p 8000:8000 risklens-api:v1.0`.
3. Check `/health` and the three README examples: the probabilities must match the ones recorded for v1.0.
