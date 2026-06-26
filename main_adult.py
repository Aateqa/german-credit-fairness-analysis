"""
Entry point for the bias detection pipeline on the Adult Income dataset.

Runs the same evaluation methodology as main.py (German Credit) so that
findings can be compared across both datasets. All model configurations,
fairness metrics, and mitigation strategies are identical; only the data
loader and output directories differ.

Execution order:
  1. Load and preprocess Adult Income data, build three feature sets
  2. Stratified 5-fold CV for all models across all three feature sets
  3. Tuned XGBoost and tuned LightGBM on proxy-reduced features
  4. In-processing mitigation (Fairlearn ExponentiatedGradient)
  5. Post-processing mitigation (Fairlearn ThresholdOptimizer)
  6. Combined summary tables and CSV export
  7. SHAP explainability analysis

Outputs are saved to graphs_adult/ and results_adult/ to avoid
overwriting the German Credit results.
"""

import warnings
warnings.filterwarnings("ignore")

import os

from config import RUN_SHAP
from data_loader_adult import load_adult_data
from metrics import print_report_tables, save_results_to_csv
from cross_validation import (
    cross_validate_standard_models,
    cross_validate_tuned_xgb_proxy,
    cross_validate_tuned_lgbm_proxy,
    cross_validate_fairlearn_lr,
    cross_validate_threshold_optimizer,
)
from shap_analysis import run_xgb_shap_analysis, run_lgbm_shap_analysis, run_groupwise_shap_analysis

GRAPH_DIR = "graphs_adult"
RESULT_DIR = "results_adult"


def main():
    os.makedirs(GRAPH_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    print(f"Output folders: {GRAPH_DIR}/  {RESULT_DIR}/")

    (
        df,
        X_original_encoded,
        X_no_sensitive_encoded,
        X_proxy_reduced_encoded,
        y,
        fairness_data,
    ) = load_adult_data()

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

    save_results_to_csv(final_results, f"{RESULT_DIR}/final_cv_results_all_models.csv")

    print("\n\nINTERPRETATION NOTES")
    print("=" * 80)
    print("""
1. Results are from 5-fold stratified cross-validation, reported as mean +- std.
2. Target variable: income >50K (1) vs <=50K (0). Class balance is 75/25.
3. Protected attributes: gender (Male/Female), age_group (under_30/30_plus),
   intersection_group (gender x age combined).
4. Proxy columns removed in proxy-reduced set: relationship, marital_status,
   occupation, native_country.
5. All model configurations and fairness metrics are identical to the
   German Credit pipeline to allow direct cross-dataset comparison.
""")

    if RUN_SHAP:
        print("\n\nSHAP EXPLAINABILITY ANALYSIS")
        print("=" * 80)

        xgb_baseline_shap = run_xgb_shap_analysis(
            model_name="XGBoost Baseline (Adult)",
            X_data=X_original_encoded,
            y_data=y,
            output_prefix=f"{GRAPH_DIR}/xgb_baseline",
        )

        xgb_no_sensitive_shap = run_xgb_shap_analysis(
            model_name="XGBoost Without Sensitive Attributes (Adult)",
            X_data=X_no_sensitive_encoded,
            y_data=y,
            output_prefix=f"{GRAPH_DIR}/xgb_no_sensitive",
        )

        xgb_proxy_reduced_shap = run_xgb_shap_analysis(
            model_name="XGBoost Proxy-Reduced (Adult)",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix=f"{GRAPH_DIR}/xgb_proxy_reduced",
        )

        run_groupwise_shap_analysis(
            model_name="XGBoost Proxy-Reduced (Adult)",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            fair_data=fairness_data,
            output_prefix=f"{GRAPH_DIR}/xgb_proxy_reduced",
            tuned=False,
            top_n=10,
        )

        tuned_xgb_proxy_shap = run_xgb_shap_analysis(
            model_name="Tuned XGBoost Proxy-Reduced (Adult)",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix=f"{GRAPH_DIR}/tuned_xgb_proxy_reduced",
            tuned=True,
        )

        lgbm_proxy_shap = run_lgbm_shap_analysis(
            model_name="Tuned LightGBM Proxy-Reduced (Adult)",
            X_data=X_proxy_reduced_encoded,
            y_data=y,
            output_prefix=f"{GRAPH_DIR}/tuned_lgbm_proxy_reduced",
        )

        from shap_analysis import _shap_comparison_bar
        _shap_comparison_bar(
            {
                "Baseline": xgb_baseline_shap,
                "No-Sensitive": xgb_no_sensitive_shap,
                "Proxy-Reduced": xgb_proxy_reduced_shap,
            },
            output_path=f"{GRAPH_DIR}/shap_feature_comparison.png",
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
