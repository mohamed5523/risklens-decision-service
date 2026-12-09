# Model defense: RiskLens

Random forest, threshold 0.14, ten inputs from the last three months. Every number below comes from `python -m src.train` and is stored in [reports/metrics.json](reports/metrics.json) unless another file is linked.

**1. Why this metric?**
Only 22.12% of accounts default (`default_rate`). A model that never predicts default would be 77.9% accurate and useless, so accuracy is not used. The team works down a call list, so what matters is how well defaulters are ranked at the top: **PR-AUC**, whose no-skill value is the default rate. The decision itself is judged by **total cost** (6 per missed default, 1 per unnecessary call, an assumption from [SCOPING.md](SCOPING.md)), with precision and recall beside it.

**2. Better than what?**
Against a `DummyClassifier(prior)` on the same five stratified folds: CV PR-AUC **0.5524 ± 0.0100** against **0.2212 ± 0.0001** (`cv`). Against the simpler candidate, logistic regression (0.5358 ± 0.0131), the forest cleared the pre-written bar of 0.5489; gradient boosting (0.5470) did not. On the test set, used once: PR-AUC 0.5396 against 0.2212, and a cost of **3,644** against **4,673** for calling everyone (the baseline's own cost-optimal policy) and 7,962 for calling no one (`test`). At the default 0.5 threshold the same model would cost 5,396.

**3. How sure are we?**
Fold-to-fold spread of the forest's PR-AUC is 0.0100. A 1,000-sample bootstrap of the test set gives PR-AUC **0.5103 to 0.5694** and cost saved against calling everyone **827 to 1,238** units (`pr_auc_95ci`, `cost_saved_95ci`), so the saving is clearly above zero. Training twice from a clean clone gives an identical `metrics.json` and model file. Not tested: performance on later months, because the data has no dates and the split is random.

**4. What did we sacrifice?**
- **Precision for recall:** at 0.14 the model catches 82.29% of defaulters but only 32.83% of calls reach one (2,234 of 3,326 calls are unnecessary). That follows from the 6:1 cost assumption; at 3:1 the threshold would be 0.27, at 10:1 it would be 0.09 (`threshold.by_cost_ratio`, curve in [reports/threshold_costs.csv](reports/threshold_costs.csv)).
- **Months 4 to 6:** using all six months gives CV PR-AUC 0.5579 ± 0.0103 (`ablation`), 0.0055 more, less than one fold standard deviation. A ten-field form an agent can fill in was judged worth that.
- **Personal attributes:** sex, education, marital status and age were never used, accepting any accuracy they might have added.
- **Simplicity:** a random forest is harder to explain than logistic regression and the model file is 5.5 MB; the rule accepted that because the gain was larger than the fold noise.

**5. Where does it fail?**
- **Revolving accounts:** when the latest status is "revolving", 161 of 380 test defaulters (42%) are missed; for accounts already late, 4 of 660 (`test.by_latest_status`). Most of the 235 missed defaulters look like normal payers last month.
- **Capacity:** the threshold recommends calling 55% of accounts (3,326 of 6,000); a team with a fixed number of calls needs a top-k list instead.
- **Assumptions:** the cost ratio, the meaning of status codes -2 and 0, and 2005 Taiwanese data. A drift in balances like the simulated one in [MONITORING.md](MONITORING.md) (`bill_1` × 1.5) would be flagged before retraining.
- **What it is not:** it ranks risk from past behaviour; it does not explain the cause or measure whether a call changes the outcome.
