"""
Cross-validation routines for the bias detection pipeline.

Four evaluation modes are provided:
  Standard models     : LR, Decision Tree, Random Forest, XGBoost, LightGBM,
                        Stacking Ensemble evaluated on each feature set
  Tuned XGBoost       : hyperparameter-tuned XGBoost on proxy-reduced features
  Tuned LightGBM      : hyperparameter-tuned LightGBM on proxy-reduced features
  In-processing       : Fairlearn ExponentiatedGradient with DemographicParity
  Post-processing     : Fairlearn ThresholdOptimizer with DP and EO constraints

All functions use stratified 5-fold CV and return a results dictionary
compatible with print_report_tables and save_results_to_csv.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer

from config import N_SPLITS, RANDOM_STATE
from models import get_models, make_xgb, make_xgb_tuned_proxy, make_lgbm_tuned, make_catboost_tuned
from metrics import (
    empty_metric_store,
    append_metric_dict,
    print_model_results,
    print_confusion_by_group,
    print_report_tables,
    DEFAULT_PROTECTED_ATTRS,
)

def find_best_threshold(y_true, y_prob):
    """
    Finds the probability threshold that gives the best F1-score.
    The search is done on the training fold only.
    """
    thresholds = np.arange(0.20, 0.71, 0.01)

    best_threshold = 0.50
    best_f1 = 0

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return best_threshold

def run_single_split_detail(X_original_encoded, X_no_sensitive_encoded,
                             X_proxy_reduced_encoded, y, fairness_data,
                             protected_attrs=None, rf_class_weight=None):
    """
    Evaluates all models on a single 80/20 stratified split and prints
    full confusion matrices broken down by protected attribute.
    Enabled via RUN_SINGLE_SPLIT_DETAIL = True in config.py.
    """
    print("\n\nSINGLE 80/20 SPLIT DETAIL")
    print("=" * 80)

    for label, X_data in [
        ("Original Features", X_original_encoded),
        ("Without Sensitive Attributes", X_no_sensitive_encoded),
        ("Proxy-Reduced Features", X_proxy_reduced_encoded),
    ]:
        print(f"\n\nSINGLE SPLIT: {label}")
        print("=" * 80)
        X_train, X_test, y_train, y_test, fair_train, fair_test = train_test_split(
            X_data, y, fairness_data,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        for name, model in get_models(rf_class_weight=rf_class_weight).items():
            if name == "Logistic Regression":
                model.fit(X_train_scaled, y_train)
                pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                pred = model.predict(X_test)

            report_name = f"{name} - {label}"
            print_model_results(report_name, y_test, pred)
            print_confusion_by_group(report_name, y_test, pred, fair_test)

def cross_validate_standard_models(X_data, y_data, fair_data, label,
                                    protected_attrs=None, rf_class_weight=None):
    """
    Runs stratified 5-fold cross-validation for all models in get_models()
    on the given feature matrix.

    Logistic Regression is fitted on StandardScaler-normalised features.
    All other models receive the raw encoded feature matrix.
    protected_attrs controls which fairness metrics are computed and printed.
    rf_class_weight is forwarded to the Random Forest — use {1:1, 0:2} for
    German Credit to prevent majority-class degenerate predictions.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print(f"\n\n5-FOLD CROSS-VALIDATION: {label}")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    model_names = list(get_models(rf_class_weight=rf_class_weight).keys())
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for {label}...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        scaler_cv = StandardScaler()
        X_train_scaled_cv = scaler_cv.fit_transform(X_train_cv)
        X_test_scaled_cv = scaler_cv.transform(X_test_cv)

        for model_name, model in get_models(rf_class_weight=rf_class_weight).items():
            if model_name == "Logistic Regression":
                model.fit(X_train_scaled_cv, y_train_cv)
                y_pred_cv = model.predict(X_test_scaled_cv)
                y_prob_cv = model.predict_proba(X_test_scaled_cv)[:, 1]
            else:
                model.fit(X_train_cv, y_train_cv)
                y_pred_cv = model.predict(X_test_cv)
                y_prob_cv = model.predict_proba(X_test_cv)[:, 1]

            append_metric_dict(
                results, model_name, y_test_cv, y_pred_cv, fair_test_cv,
                y_prob=y_prob_cv, protected_attrs=protected_attrs,
            )

    print_report_tables(results, f"CV REPORT TABLES: {label}", protected_attrs=protected_attrs)
    return results

def cross_validate_tuned_xgb_proxy(X_data, y_data, fair_data, protected_attrs=None):
    """
    Evaluates the tuned XGBoost configuration on the proxy-reduced feature set
    using stratified 5-fold cross-validation.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\n5-FOLD CROSS-VALIDATION: TUNED XGBOOST PROXY-REDUCED")
    print("=" * 80)

    model_names = ["Tuned XGBoost proxy-reduced"]
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Tuned XGBoost proxy-reduced...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        model = make_xgb_tuned_proxy()
        model.fit(X_train_cv, y_train_cv)
        y_prob_cv = model.predict_proba(X_test_cv)[:, 1]
        y_pred_cv = model.predict(X_test_cv)

        append_metric_dict(
            results, "Tuned XGBoost proxy-reduced", y_test_cv, y_pred_cv, fair_test_cv,
            y_prob=y_prob_cv, protected_attrs=protected_attrs,
        )

    print_report_tables(results, "CV REPORT TABLES: TUNED XGBOOST PROXY-REDUCED", protected_attrs=protected_attrs)
    return results

def cross_validate_tuned_lgbm_proxy(X_data, y_data, fair_data, protected_attrs=None):
    """
    Evaluates the tuned LightGBM configuration on the proxy-reduced feature set
    using stratified 5-fold cross-validation.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\n5-FOLD CROSS-VALIDATION: TUNED LIGHTGBM PROXY-REDUCED")
    print("=" * 80)

    model_names = ["Tuned LightGBM proxy-reduced"]
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Tuned LightGBM proxy-reduced...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        model = make_lgbm_tuned()
        model.fit(X_train_cv, y_train_cv)
        y_prob_cv = model.predict_proba(X_test_cv)[:, 1]
        y_pred_cv = model.predict(X_test_cv)

        append_metric_dict(
            results, "Tuned LightGBM proxy-reduced", y_test_cv, y_pred_cv, fair_test_cv,
            y_prob=y_prob_cv, protected_attrs=protected_attrs,
        )

    print_report_tables(results, "CV REPORT TABLES: TUNED LIGHTGBM PROXY-REDUCED", protected_attrs=protected_attrs)
    return results

def cross_validate_fairlearn_lr(X_data, y_data, fair_data, protected_attrs=None):
    """
    In-processing mitigation using Fairlearn's ExponentiatedGradient with a
    DemographicParity constraint applied to Logistic Regression.

    Three configurations are evaluated, each constraining a different protected
    attribute: gender, age_group, and intersection_group.
    Features are standardised before fitting because the base estimator is LR.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\n5-FOLD CROSS-VALIDATION: IN-PROCESSING MITIGATION")
    print("=" * 80)

    model_names = [
        "Fairlearn LR - Gender Demographic Parity",
        "Fairlearn LR - Age Demographic Parity",
        "Fairlearn LR - Intersection Demographic Parity",
    ]
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    configs = [
        ("Fairlearn LR - Gender Demographic Parity", "gender"),
        ("Fairlearn LR - Age Demographic Parity", "age_group"),
        ("Fairlearn LR - Intersection Demographic Parity", "intersection_group"),
    ]

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Fairlearn LR...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_train_cv = fair_data.iloc[train_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        scaler_cv = StandardScaler()
        X_train_scaled_cv = scaler_cv.fit_transform(X_train_cv)
        X_test_scaled_cv = scaler_cv.transform(X_test_cv)

        for model_name, sensitive_col in configs:
            fair_model = ExponentiatedGradient(
                estimator=LogisticRegression(max_iter=10000, solver="liblinear"),
                constraints=DemographicParity(),
            )
            fair_model.fit(
                X_train_scaled_cv,
                y_train_cv,
                sensitive_features=fair_train_cv[sensitive_col],
            )
            y_pred_cv = fair_model.predict(X_test_scaled_cv)
            # ExponentiatedGradient does not expose predict_proba; AUC is recorded as NaN
            append_metric_dict(
                results, model_name, y_test_cv, y_pred_cv, fair_test_cv,
                y_prob=None, protected_attrs=protected_attrs,
            )

    print_report_tables(results, "CV REPORT TABLES: IN-PROCESSING MITIGATION", protected_attrs=protected_attrs)
    return results

def cross_validate_threshold_optimizer(X_data, y_data, fair_data, protected_attrs=None):
    """
    Post-processing mitigation using Fairlearn's ThresholdOptimizer.

    Group-specific decision thresholds are learned to satisfy either
    DemographicParity or EqualizedOdds constraints on the XGBoost base model.

    Sensitive features are passed as numpy arrays to avoid a dtype conflict
    between pandas 2.x categorical columns and fairlearn's internal float32
    interpolated thresholder.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\n5-FOLD CROSS-VALIDATION: POST-PROCESSING MITIGATION")
    print("=" * 80)

    model_names = [
        "XGBoost no-sensitive + ThresholdOptimizer Gender DP",
        "XGBoost no-sensitive + ThresholdOptimizer Age DP",
        "XGBoost no-sensitive + ThresholdOptimizer Intersection DP",
        "XGBoost no-sensitive + ThresholdOptimizer Intersection EO",
    ]
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    configs = [
        ("XGBoost no-sensitive + ThresholdOptimizer Gender DP", "gender", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Age DP", "age_group", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Intersection DP", "intersection_group", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Intersection EO", "intersection_group", "equalized_odds"),
    ]

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for ThresholdOptimizer...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_train_cv = fair_data.iloc[train_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        for model_name, sensitive_col, constraint in configs:
            threshold_model = ThresholdOptimizer(
                estimator=make_xgb(),
                constraints=constraint,
                objective="balanced_accuracy_score",
                predict_method="predict_proba",
                prefit=False,
            )
            threshold_model.fit(
                X_train_cv,
                y_train_cv,
                sensitive_features=fair_train_cv[sensitive_col].to_numpy(),
            )
            y_pred_cv = threshold_model.predict(
                X_test_cv,
                sensitive_features=fair_test_cv[sensitive_col].to_numpy(),
            )
            # ThresholdOptimizer does not expose predict_proba; AUC is recorded as NaN
            append_metric_dict(
                results, model_name, y_test_cv, y_pred_cv, fair_test_cv,
                y_prob=None, protected_attrs=protected_attrs,
            )

    print_report_tables(results, "CV REPORT TABLES: POST-PROCESSING MITIGATION", protected_attrs=protected_attrs)
    return results

def cross_validate_tuned_catboost_proxy(X_data, y_data, fair_data, protected_attrs=None):
    """
    Evaluates the tuned CatBoost configuration on the proxy-reduced feature set
    using stratified 5-fold cross-validation.
    Uses standard 0.5 decision threshold — no threshold search — so improvements
    come solely from better hyperparameters, not threshold fitting to training data.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\n5-FOLD CROSS-VALIDATION: TUNED CATBOOST PROXY-REDUCED")
    print("=" * 80)

    model_names = ["Tuned CatBoost proxy-reduced"]
    results = empty_metric_store(model_names, protected_attrs=protected_attrs)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Tuned CatBoost proxy-reduced...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        model = make_catboost_tuned()
        model.fit(X_train_cv, y_train_cv)
        y_prob_cv = model.predict_proba(X_test_cv)[:, 1]
        y_pred_cv = model.predict(X_test_cv)

        append_metric_dict(
            results, "Tuned CatBoost proxy-reduced", y_test_cv, y_pred_cv, fair_test_cv,
            y_prob=y_prob_cv, protected_attrs=protected_attrs,
        )

    print_report_tables(results, "CV REPORT TABLES: TUNED CATBOOST PROXY-REDUCED", protected_attrs=protected_attrs)
    return results
