"""
Entry point for the bias detection pipeline on the German Credit dataset.

Execution order:
  1. Load and preprocess data, build three feature sets
  2. Optional hyperparameter tuning (controlled by RUN_TUNING in config.py)
  3. Optional single-split detail (controlled by RUN_SINGLE_SPLIT_DETAIL)
  4. Stratified 5-fold CV for all models across all three feature sets
  5. Tuned XGBoost and tuned LightGBM on proxy-reduced features
  6. In-processing mitigation (Fairlearn ExponentiatedGradient)
  7. Post-processing mitigation (Fairlearn ThresholdOptimizer)
  8. Combined summary tables and CSV export
  9. SHAP explainability analysis (controlled by RUN_SHAP in config.py)
"""

import warnings
warnings.filterwarnings("ignore")

import os

from config import RUN_TUNING, RUN_SHAP, RUN_SINGLE_SPLIT_DETAIL
from data_loader import load_data
from models import run_optional_xgb_tuning
from metrics import print_report_tables, save_results_to_csv
from cross_validation import (
    run_single_split_detail,
    cross_validate_standard_models,
    cross_validate_tuned_xgb_proxy,
    cross_validate_tuned_lgbm_proxy,
    cross_validate_fairlearn_lr,
    cross_validate_threshold_optimizer,
)
from shap_analysis import run_xgb_shap_analysis, run_lgbm_shap_analysis, run_groupwise_shap_analysis

def main():
    os.makedirs("graphs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    print("Output folders: graphs/  results/")

    (
        df,
        X_original_encoded,
        X_no_sensitive_encoded,
        X_proxy_reduced_encoded,
        y,
        fairness_data,
    ) = load_data()

    if RUN_TUNING:
        run_optional_xgb_tuning(X_proxy_reduced_encoded, y)

    if RUN_SINGLE_SPLIT_DETAIL:
        run_single_split_detail(
            X_original_encoded,
            X_no_sensitive_encoded,
            X_proxy_reduced_encoded,
            y,
            fairness_data,
        )

    # Baseline evaluation across all three feature sets
    cv_results_original = cross_validate_standard_models(
        X_original_encoded, y, fairness_data, "Original Features"
    )
    cv_results_no_sensitive = cross_validate_standard_models(
        X_no_sensitive_encoded, y, fairness_data, "Without Sensitive Attributes"
    )
    cv_results_proxy_reduced = cross_validate_standard_models(
        X_proxy_reduced_encoded, y, fairness_data,
        "Without Sensitive Attributes + Proxy-Reduced Features"
    )

    # Combine baseline results for a single comparison table
    combined_standard_cv_results = {}
    for model_name, metrics in cv_results_original.items():
        combined_standard_cv_results[f"{model_name} baseline"] = metrics
    for model_name, metrics in cv_results_no_sensitive.items():
        combined_standard_cv_results[f"{model_name} no-sensitive"] = metrics
    for model_name, metrics in cv_results_proxy_reduced.items():
        combined_standard_cv_results[f"{model_name} proxy-reduced"] = metrics

    print_report_tables(
        combined_standard_cv_results,
        "FINAL MAIN CROSS-VALIDATED TABLES: BASELINE VS NO-SENSITIVE VS PROXY-REDUCED MODELS",
    )

    # Tuned models on proxy-reduced features
    cv_results_tuned_xgb_proxy = cross_validate_tuned_xgb_proxy(
        X_proxy_reduced_encoded, y, fairness_data
    )
    cv_results_tuned_lgbm_proxy = cross_validate_tuned_lgbm_proxy(
        X_proxy_reduced_encoded, y, fairness_data
    )

    # In-processing fairness mitigation
    cv_results_inprocessing = cross_validate_fairlearn_lr(
        X_original_encoded, y, fairness_data
    )

    # Post-processing fairness mitigation
    cv_results_postprocessing = cross_validate_threshold_optimizer(
        X_no_sensitive_encoded, y, fairness_data
    )

    # Final combined table covering all model configurations
    final_results = {}
    final_results.update(combined_standard_cv_results)
    final_results.update(cv_results_tuned_xgb_proxy)
    final_results.update(cv_results_tuned_lgbm_proxy)
    final_results.update(cv_results_inprocessing)
    final_results.update(cv_results_postprocessing)

    print_report_tables(
        final_results,
        "FINAL FULL CROSS-VALIDATED RESULTS: ALL MODELS AND MITIGATION STRATEGIES",
    )

    save_results_to_csv(final_results, "results/final_cv_results_all_models.csv")

    print("\n\nINTERPRETATION NOTES")
    print("=" * 80)
    print("""
1. Main results are reported with 5-fold cross-validation as mean +- standard deviation.
2. Predictive metrics include accuracy, precision, recall, F1-score, and error rate.
3. Demographic parity metrics include DP Difference and Disparate Impact Ratio.
4. Error-rate parity metrics include TPR gap, FPR gap, FNR gap, and Equalized Odds Difference.
5. TPR gap is also Equal Opportunity Difference because positive class = approved.
6. FNR gap captures false rejection disparity: good applicants wrongly denied.
7. FPR gap captures bad-risk applicants wrongly approved.
8. The final full table compares baseline, no-sensitive, proxy-reduced, tuned models,
   in-processing, and post-processing methods.
9. Tuned XGBoost and LightGBM parameters were derived from RandomizedSearchCV on the
   proxy-reduced feature set and are included as separate models for fairness comparison.
""")

    if RUN_SHAP:
        print("\n\nSHAP EXPLAINABILITY ANALYSIS")
        print("=" * 80)

        xgb_baseline_shap = run_xgb_shap_analysis(
            model_name="XGBoost Baseline",
            X_data=X_original_encoded,
            y_data=y,
            output_prefix="graphs/xgb_baseline",
        )

        xgb_no_sensitive_shap = run_xgb_shap_analysis(
            model_name="XGBoost Without Sensitive Attributes",
            X_data=X_no_sensitive_encoded,
            y_data=y,
            output_prefix="graphs/xgb_no_sensitive",
        )

        xgb_proxy_reduced_shap = run_xgb_shap_analysis(
            model_name="XGBoost Proxy-Reduced",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix="graphs/xgb_proxy_reduced",
        )

        xgb_proxy_reduced_groupwise = run_groupwise_shap_analysis(
            model_name="XGBoost Proxy-Reduced",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            fair_data=fairness_data,
            output_prefix="graphs/xgb_proxy_reduced",
            tuned=False,
            top_n=10,
        )

        tuned_xgb_proxy_shap = run_xgb_shap_analysis(
            model_name="Tuned XGBoost Proxy-Reduced",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix="graphs/tuned_xgb_proxy_reduced",
            tuned=True,
        )

        lgbm_proxy_shap = run_lgbm_shap_analysis(
            model_name="Tuned LightGBM Proxy-Reduced",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix="graphs/tuned_lgbm_proxy_reduced",
        )

        from shap_analysis import _shap_comparison_bar
        _shap_comparison_bar(
            {
                "Baseline": xgb_baseline_shap,
                "No-Sensitive": xgb_no_sensitive_shap,
                "Proxy-Reduced": xgb_proxy_reduced_shap,
            },
            output_path="graphs/shap_feature_comparison.png",
        )

        print("\n\nSHAP FEATURE COMPARISON: TOP 15")
        print("=" * 80)
        print("\nXGBoost Baseline:")
        print(xgb_baseline_shap.head(15).to_string(index=False))
        print("\nXGBoost Without Sensitive Attributes:")
        print(xgb_no_sensitive_shap.head(15).to_string(index=False))
        print("\nXGBoost Proxy-Reduced:")
        print(xgb_proxy_reduced_shap.head(15).to_string(index=False))
        print("\nTuned XGBoost Proxy-Reduced:")
        print(tuned_xgb_proxy_shap.head(15).to_string(index=False))
        print("\nTuned LightGBM Proxy-Reduced:")
        print(lgbm_proxy_shap.head(15).to_string(index=False))

if __name__ == "__main__":
    main()
