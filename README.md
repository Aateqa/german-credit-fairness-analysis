# Bias Detection in Credit Scoring and Income Prediction

A machine learning fairness project investigating algorithmic bias in the German Credit dataset and UCI Adult Income dataset. The pipeline evaluates nine classification models across three feature sets, quantifies discrimination against protected groups using six fairness metrics, applies mitigation strategies, and surfaces the fundamental tension between demographic parity and equalized odds — an empirical demonstration of Chouldechova's impossibility theorem.

---

## Research Questions

1. Do credit scoring models produce systematically unfair outcomes for applicants defined by gender, age, or their intersection?
2. Does removing sensitive features eliminate bias, or does it persist through proxy discrimination?
3. Can post-processing mitigation reduce bias without unacceptable accuracy loss?
4. Is it possible to simultaneously satisfy demographic parity and equalized odds?

---

## Datasets

This project uses two public benchmark datasets to investigate algorithmic fairness across credit-risk assessment and income prediction.

### UCI Statlog (German Credit)

The German Credit dataset contains information about 1,000 credit applicants described using 20 financial, demographic, and employment-related attributes. The prediction task is to classify each applicant as having either good or bad credit risk.

- **Records:** 1,000 applicants
- **Features:** 20
- **Target:** Good or bad credit risk
- **Class distribution:**
  - 700 good-credit applicants (70%)
  - 300 bad-credit applicants (30%)
- **Protected attributes:**
  - `gender`, derived from `personal_status_sex`
  - `age_group`, divided into `under_30` and `30_plus`
  - `intersection_group`, combining gender and age group
- **Dataset file:** `german.data`

The original `personal_status_sex` feature combines marital status and gender. Gender categories are derived from this feature during preprocessing.

### UCI Adult Income

The Adult Income dataset contains demographic, educational, employment, and financial information collected from United States census data. The prediction task is to determine whether an individual's annual income exceeds $50,000.

The original training and test files are combined before preprocessing. Records containing missing values represented by `?` are removed.

- **Records after preprocessing:** 45,222
- **Target:** Income `>50K` or `<=50K`
- **Approximate class distribution:**
  - 75% earn `<=50K`
  - 25% earn `>50K`
- **Protected attributes:**
  - `gender`
  - `age_group`
  - `race_group`
  - `intersection_group`, combining gender and age group
- **Dataset files:**
  - `adult.data`
  - `adult.test`

The Adult Income dataset provides a larger and more demographically diverse evaluation setting, allowing the project to examine gender, age, race, and intersectional disparities.

### Dataset Summary

| Dataset | Application | Prediction Target | Protected Groups |
|---|---|---|---|
| German Credit | Credit-risk assessment | Good or bad credit risk | Gender, age, gender-age intersection |
| Adult Income | Income classification | Income above or below $50K | Gender, age, race, gender-age intersection |


---

## Project Structure

```
.
├── german.data                     German Credit raw dataset
├── adult.data / adult.test         Adult Income raw dataset (train + test splits)
├── config.py                       Global constants and pipeline feature flags
├── data_loader.py                  German Credit: loading, feature engineering, feature sets
├── data_loader_adult.py            Adult Income: loading, feature engineering, feature sets
├── models.py                       Model factory functions (all models)
├── metrics.py                      Fairness and predictive metric computation and reporting
├── cross_validation.py             All CV routines (standard, tuned, Fairlearn)
├── shap_analysis.py                SHAP global and group-wise explainability
├── counterfactual_fairness_german.py  Ceteris paribus gender counterfactual (10-seed)
├── counterfactual_fairness_adult.py   Same for Adult Income
├── plot_calibration_roc_german.py  Calibration and ROC curves by group (German)
├── plot_calibration_roc_adult.py   Same for Adult Income
├── plot_tradeoffs.py               Accuracy vs fairness tradeoff scatter plot
├── main.py                         Pipeline entry point (German Credit)
├── main_adult.py                   Pipeline entry point (Adult Income)
├── graphs/                         Auto-generated PNG plots (German)
├── graphs_adult/                   Auto-generated PNG plots (Adult)
├── results/                        Auto-generated CSV results (German)
└── results_adult/                  Auto-generated CSV results (Adult)
```

---

## Models

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline with StandardScaler normalisation |
| Decision Tree | Depth-limited to 4 to prevent overfitting |
| Random Forest | n_estimators=100, max_depth=5, no class weighting |
| XGBoost | Gradient boosted trees with log-loss objective |
| LightGBM | Leaf-wise boosting with regularisation |
| CatBoost | Native gradient boosting via ordered target statistics |
| Stacking Ensemble | LR + RF + XGBoost + LightGBM + CatBoost base learners with LR meta-learner |
| Tuned XGBoost | Stronger regularisation (gamma, reg_alpha, reg_lambda) on proxy-reduced features |
| Tuned LightGBM | Extended depth, lower learning rate, bagging on proxy-reduced features |
| Fairlearn ExponentiatedGradient | In-processing LR constrained by DemographicParity |
| Fairlearn ThresholdOptimizer | Post-processing XGBoost with group-specific thresholds |

---

## Feature Sets

Three feature configurations are evaluated to study the effect of removing sensitive information:

| Feature Set | Description |
|---|---|
| Original | All features encoded, sensitive attributes included |
| No-sensitive | `age` and `sex` (or `personal_status_sex`) removed |
| Proxy-reduced | Sensitive features plus correlated proxies removed |

**German proxy columns removed:** `employment_since`, `housing`, `property`, `telephone`, `foreign_worker`

**Adult proxy columns removed:** `relationship`, `marital_status`, `occupation`, `native_country`

---

## Fairness Metrics

All metrics computed per protected attribute using 5-fold stratified cross-validation (mean ± std).

| Metric | Description |
|---|---|
| Demographic Parity Difference | Approval rate gap between groups (0 = fair) |
| Disparate Impact Ratio | Ratio of approval rates; below 0.8 triggers the 80% legal rule |
| TPR Gap | True positive rate gap; measures equal opportunity for qualified applicants |
| FPR Gap | False positive rate gap; measures false approval disparity |
| FNR Gap | False negative rate gap; measures false rejection disparity |
| Equalized Odds Difference | Combined TPR and FPR gap across groups |

---

## Key Findings

### German Credit

- **Proxy discrimination persists after removing sensitive features.** When `personal_status_sex` is removed, `employment_since` SHAP importance rises by approximately 31%, indicating the model compensates through correlated proxy features rather than relying on the sex column directly.
- **Counterfactual flip rate is only ~5.2%.** When sex is swapped in isolation (ceteris paribus), the model changes its decision for only 5.2% of applicants — confirming bias operates through proxies, not the direct sex feature.
- **`checking_account_A14` (no checking account) is the most influential feature** across all feature sets (mean absolute SHAP > 0.6). Its effect on approval is substantially larger for the 30-plus age group than for under-30 applicants.
- **Post-processing ThresholdOptimizer** achieves the best fairness result, but improving demographic parity worsens equalized odds — an empirical demonstration of Chouldechova's impossibility theorem.

### Adult Income

- **Gender bias is severe and persistent.** Male applicants are approved for income >50K at significantly higher rates across all feature sets. Baseline Gender DP Difference ≈ 0.187 for Logistic Regression.
- **Race disparity persists even in the proxy-reduced feature set.** After removing `relationship`, `marital_status`, `occupation`, and `native_country`, Race DP Difference remains ≈ 0.11–0.14 across models, indicating residual racial encoding in the remaining features (`education_num`, `hours_per_week`, `capital_gain`).
- **Fairness impossibility theorem surfaces directly:** Fairlearn LR with Gender Demographic Parity constraint reduces Gender DP Difference to ~0.045 but raises Equalized Odds Difference to ~0.15–0.30. Satisfying DP worsens EO when group base rates differ.

---

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Pipeline

```bash
# German Credit
python main.py 2>&1 | tee run_output.log

# Adult Income
python main_adult.py 2>&1 | tee run_output_adult.log
```

Output folders `graphs/`, `results/`, `graphs_adult/`, `results_adult/` are created automatically.

---

## Configuration

Edit `config.py` to control optional pipeline stages:

| Flag | Default | Effect |
|---|---|---|
| `RUN_TUNING` | `False` | Run RandomizedSearchCV for XGBoost before main CV |
| `RUN_SHAP` | `True` | Run SHAP analysis and save plots after CV |
| `RUN_SINGLE_SPLIT_DETAIL` | `False` | Print per-group confusion matrices on a single 80/20 split |
| `RUN_COUNTERFACTUAL` | `True` | Run 10-seed ceteris paribus counterfactual analysis |
| `RUN_CALIBRATION` | `True` | Generate calibration and ROC curves by group |

---

## Dependencies

| Package | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| numpy | Numerical computation |
| scikit-learn | Models, cross-validation, preprocessing |
| xgboost | Gradient boosted trees |
| lightgbm | Leaf-wise gradient boosting |
| catboost | Ordered target statistics gradient boosting |
| fairlearn | Fairness metrics, in-processing and post-processing mitigation |
| shap | SHAP explainability for tree models |
| matplotlib | Plot generation |
| scipy | Calibration and statistical utilities |

---

## References

- Hofmann, H. (1994). **Statlog (German Credit Data)**. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- Becker, B. and Kohavi, R. (1996). **Adult**. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/2/adult
