# Bias Detection in Credit Risk Scoring

A machine learning project that investigates algorithmic bias in the German Credit dataset. The pipeline evaluates six classification models across three feature sets, quantifies discrimination against protected groups using industry-standard fairness metrics, and applies pre-processing, in-processing, and post-processing mitigation strategies.

---

## Research Question

Do credit scoring models trained on the German Credit dataset produce systematically unfair outcomes for applicants defined by gender, age, or their intersection and can bias be reduced without unacceptable loss of predictive accuracy?

---

## Dataset

**UCI Statlog (German Credit Data)**
- 1000 applicants, 20 features, binary outcome (good / bad credit risk)
- Protected attributes derived: `gender` (from `personal_status_sex`), `age_group` (under 30 / 30 plus), `intersection_group` (gender x age combined)
- Class distribution: 700 approved (70%), 300 denied (30%)

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

---

## Project Structure

```
.
├── german.data                   Raw dataset
├── config.py                     Global constants and pipeline flags
├── data_loader.py                Data loading, feature engineering, feature set construction
├── models.py                     Model factory functions (XGBoost, LightGBM, Stacking, etc.)
├── metrics.py                    Fairness and predictive metric computation and reporting
├── cross_validation.py           All cross-validation routines
├── shap_analysis.py              SHAP global and group-wise explainability
├── main.py                       Pipeline orchestration
├── loan_fairness.py              Alternate entry point
├── graphs/                       Auto-generated PNG plots
└── results/                      Auto-generated CSV result files
```

---

## Models

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline with StandardScaler normalisation |
| Decision Tree | Depth-limited to 4 to reduce overfitting |
| Random Forest | Class-weight balanced to handle 70/30 imbalance |
| XGBoost | Gradient boosted trees with log-loss objective |
| LightGBM | Leaf-wise boosting; generally stronger on small tabular data |
| Stacking Ensemble | LR + RF + XGBoost + LightGBM base learners with LR meta-learner |
| Tuned XGBoost | Parameters from RandomizedSearchCV on proxy-reduced features |
| Tuned LightGBM | Extended depth and bagging on proxy-reduced features |

---

## Feature Sets

Three feature configurations are evaluated to study the effect of removing sensitive information:

| Feature Set | Description |
|---|---|
| Original | All 20 features encoded |
| No-sensitive | `age` and `personal_status_sex` removed |
| Proxy-reduced | Sensitive features plus correlated proxies removed (`employment_since`, `housing`, `property`, `telephone`, `foreign_worker`) |

---

## Fairness Metrics

All metrics are computed per protected attribute (gender, age group, intersection) using 5-fold stratified cross-validation, reported as mean ± standard deviation.

| Metric | Description |
|---|---|
| Demographic Parity Difference | Approval rate gap between groups (0 = perfectly fair) |
| Disparate Impact Ratio | Ratio of approval rates; below 0.8 triggers the 80% legal rule |
| TPR Gap | True positive rate gap; measures equal opportunity for creditworthy applicants |
| FPR Gap | False positive rate gap; measures false approval disparity |
| FNR Gap | False negative rate gap; measures false rejection disparity |
| Equalized Odds Difference | Combined TPR and FPR gap across groups |

---

## Mitigation Strategies

**Pre-processing** - removing sensitive and proxy attributes from the feature set before training.

**In-processing** - Fairlearn `ExponentiatedGradient` applied to Logistic Regression with a `DemographicParity` constraint during training. Three configurations: constrained on gender, age group, and their intersection.

**Post-processing** - Fairlearn `ThresholdOptimizer` applied to XGBoost predictions after training. Group-specific decision thresholds are calibrated to satisfy `DemographicParity` or `EqualizedOdds`. Four configurations tested.

---

## Key Findings

- **Proxy discrimination persists after removing sensitive features.** When `age` and `personal_status_sex` are removed, `employment_since` SHAP importance increases by approximately 54%, indicating the model compensates through correlated proxy features.
- **Proxy-reduced LightGBM achieves the best accuracy-fairness balance** at 76.1% accuracy with Gender Disparate Impact Ratio of 0.965, well above the 0.8 legal threshold.
- **`checking_account_A14` (no checking account) is the single most influential feature** across all feature sets, with a mean absolute SHAP value over 0.6. Its effect on approval is substantially larger for the 30-plus age group than for under-30 applicants, which is the primary mechanism of age-based disparity.
- **Post-processing ThresholdOptimizer (Intersection EO)** reduces Gender DP Difference to 0.019 and maintains Disparate Impact Ratio at 0.972, the strongest fairness result in the experiment.
- **Accuracy ceiling for this dataset is approximately 76-78%** with standard methods. The published Bayes error rate for German Credit is estimated at 20-22%, meaning the best achievable accuracy without overfitting is around 78-80%.

---

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install pandas scikit-learn xgboost lightgbm fairlearn shap matplotlib
```

---

## Running the Pipeline

```bash
python main.py
```

Or equivalently:

```bash
python loan_fairness.py
```

Output folders `graphs/` and `results/` are created automatically on each run.

---

## Configuration

Edit `config.py` to control optional pipeline stages:

| Flag | Default | Effect |
|---|---|---|
| `RUN_TUNING` | `False` | Run RandomizedSearchCV for XGBoost before main evaluation |
| `RUN_SHAP` | `True` | Run SHAP analysis and save plots after cross-validation |
| `RUN_SINGLE_SPLIT_DETAIL` | `False` | Print per-group confusion matrices on a single 80/20 split |

---

## Dependencies

| Package | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| scikit-learn | Models, cross-validation, preprocessing |
| xgboost | Gradient boosted trees |
| lightgbm | Leaf-wise gradient boosting |
| fairlearn | In-processing and post-processing mitigation, fairness metrics |
| shap | SHAP explainability for tree models |
| matplotlib | Plot generation |
