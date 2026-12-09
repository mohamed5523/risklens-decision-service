# Scoping: RiskLens

Written before any model was trained. The baseline, metric, costs, threshold method and selection rule below are fixed; a change would need a new commit that explains why.

## Decision

A credit card issuer's collections team can phone a limited number of customers each month, before the next payment is due, to offer a reminder or a payment plan. Every month the team decides **which accounts to call**. RiskLens returns, for one account, the probability that the customer misses next month's payment and a recommended action: **call** or **no call**.

- Who acts on a prediction: a collections agent, who sees the probability and the recommendation and makes the call or not.
- What the model does not do: it does not approve, refuse or price credit, and it is not used without a person reading the result.

## Target

`default_next_month` from the dataset: 1 if the customer defaulted on the payment due in October 2005, 0 otherwise. Positive class = default.

## Costs (assumptions)

| Outcome | Meaning | Assumed cost |
|---|---|---|
| False negative | a customer who will default is not called | 6 units |
| False positive | a customer who would have paid is called | 1 unit |
| True positive or true negative | the right action | 0 |

The 6:1 ratio is an assumption, not a measured figure: a missed default is taken to cost about six times an unnecessary call (lost balance and collection effort against a few minutes of an agent's time). A business owner would have to confirm it. The threshold will also be reported for other ratios to show how much the decision depends on this one.

## Data

- Source: UCI Machine Learning Repository, *Default of Credit Card Clients*, dataset 350, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients, DOI 10.24432/C55S3H, donated 2016 by I-Cheng Yeh.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), which allows reuse with attribution.
- Size: 30,000 rows (one per card account, Taiwan, April to September 2005) and 23 input variables plus the target.
- Personal data: there are no names, account numbers or contact details. `ID` is a row number and is dropped. The raw file is not committed; `src/get_data.py` downloads it from UCI and checks its SHA-256.

### Inputs the model will use

Only account behaviour, from the three most recent months:

| Input | Source column | Meaning |
|---|---|---|
| credit_limit | LIMIT_BAL | credit limit, NT dollars |
| status_1, status_2, status_3 | PAY_0, PAY_2, PAY_3 | repayment status in September, August, July |
| bill_1, bill_2, bill_3 | BILL_AMT1, BILL_AMT2, BILL_AMT3 | statement balance, same months |
| paid_1, paid_2, paid_3 | PAY_AMT1, PAY_AMT2, PAY_AMT3 | amount paid, same months |

Derived inside the pipeline: `utilisation` (bill_1 / credit_limit), `payment_ratio` (paid_1 / bill_2, set to 1 when nothing was owed) and `months_late` (number of the three months with a payment delay).

Not used:

- `SEX`, `MARRIAGE`, `AGE` and `EDUCATION`: personal attributes. Whether someone gets a call should depend on how the account is used, not on who the person is.
- Months 4 to 6 (`PAY_4` to `PAY_6`, `BILL_AMT4` to `6`, `PAY_AMT4` to `6`): the demo form has to stay short enough for an agent to fill in. The cost of leaving them out will be measured with one extra MLflow run and reported, not used to pick the model.

Repayment status codes: -1 paid in full, 1 to 9 months of delay (from the UCI documentation). The codes -2 and 0 appear in the data but are not documented; they are read as "no balance to pay" and "revolving credit (minimum paid)", the usual interpretation of this dataset, and this is stated as an assumption. The API and the demo show these codes as words.

### Leakage check

All inputs are known before the October payment is due. There is no column recorded after the outcome and no date column, so the split is random rather than by time (stated as a limitation).

## Validation

- One stratified 80/20 train/test split, `random_state` 42. The test part is used once, at the end, after the model and the threshold are chosen.
- One `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training part, shared by the baseline and every candidate.
- All learned preprocessing (scaling, encoding, derived features) sits inside the scikit-learn pipeline.

## Baseline and metric

- Baseline: `DummyClassifier(strategy="prior")`, which gives every account the training default rate. Its PR-AUC equals the default rate, so it is the line to beat.
- Main metric: **PR-AUC** (average precision). About one account in five defaults, so accuracy would look good for a model that never predicts default; PR-AUC focuses on how well the risky accounts are ranked at the top of the call list. ROC-AUC is reported next to it.
- Decision metric: total cost on the test set (6 per missed default, 1 per unnecessary call), with precision, recall and the four counts.

## Candidates

1. Logistic regression (scaled numeric inputs, one-hot encoded statuses)
2. Random forest
3. Histogram gradient boosting

## Selection rule

> Logistic regression is the default choice. A tree model replaces it only if its mean CV PR-AUC is higher than logistic regression's by more than one standard deviation of logistic regression's five fold scores. If both tree models clear that bar, the one with the higher mean CV PR-AUC is chosen. The chosen model must have a higher mean CV PR-AUC than the baseline, otherwise nothing is deployed.

## Threshold rule

> Using out-of-fold probabilities from the training part only (the same five folds), try every threshold from 0.05 to 0.95 in steps of 0.01 and keep the one with the lowest total cost (6 × false negatives + 1 × false positives). If two thresholds tie, keep the higher one (fewer calls).

## Assumptions

- The 6:1 cost ratio, and that a call is the only action.
- The meaning of status codes -2 and 0.
- Data from 2005 in Taiwan says nothing direct about customers today or elsewhere; results show the method works on this dataset only.
