"""
Metric computation, aggregation, and reporting for the bias detection pipeline.

Covers two categories of metrics:
  Predictive performance  : accuracy, precision, recall, F1, error rate
  Fairness metrics        : demographic parity difference/ratio, equalized odds
                            difference, TPR/FPR/FNR gap per protected attribute
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from fairlearn.metrics import (
    MetricFrame,
    true_positive_rate,
    false_positive_rate,
    false_negative_rate,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)

def safe_precision(y_true, y_pred):
    """Returns precision with zero_division=0 to handle empty prediction sets."""
    return precision_score(y_true, y_pred, zero_division=0)

def safe_recall(y_true, y_pred):
    """Returns recall with zero_division=0 to handle empty prediction sets."""
    return recall_score(y_true, y_pred, zero_division=0)

def safe_f1(y_true, y_pred):
    """Returns F1 score with zero_division=0 to handle empty prediction sets."""
    return f1_score(y_true, y_pred, zero_division=0)

def mean_std(values):
    """Formats a list of fold-level values as 'mean ± std' to 3 decimal places."""
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"

def group_metric_gap(y_true, y_pred, sensitive_features, metric_func):
    """
    Computes the max-minus-min gap for a given metric across all groups defined
    by sensitive_features. Uses Fairlearn's MetricFrame for group-level evaluation.
    """
    metric_frame = MetricFrame(
        metrics=metric_func,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    values = metric_frame.by_group.astype(float)
    return values.max() - values.min()

def empty_metric_store(model_names):
    """
    Initialises a dictionary of empty lists for every tracked metric,
    keyed by model name. Fold results are appended to these lists during CV.
    """
    results = {}
    for model_name in model_names:
        results[model_name] = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "error_rate": [],
            "gender_dp_diff": [],
            "gender_di_ratio": [],
            "gender_tpr_gap": [],
            "gender_fpr_gap": [],
            "gender_fnr_gap": [],
            "gender_eo_diff": [],
            "age_dp_diff": [],
            "age_di_ratio": [],
            "age_tpr_gap": [],
            "age_fpr_gap": [],
            "age_fnr_gap": [],
            "age_eo_diff": [],
            "intersection_dp_diff": [],
            "intersection_di_ratio": [],
            "intersection_tpr_gap": [],
            "intersection_fpr_gap": [],
            "intersection_fnr_gap": [],
            "intersection_eo_diff": [],
        }
    return results

def append_metric_dict(results, model_name, y_true, y_pred, fair_test):
    """
    Computes all predictive and fairness metrics for one fold and appends
    them to the corresponding lists in results[model_name].

    Fairness metrics are computed for gender, age_group, and intersection_group.
    The Disparate Impact Ratio threshold of 0.8 is the standard legal benchmark
    used to identify potential adverse impact under the 80% rule.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    error_rate = 1 - acc

    results[model_name]["accuracy"].append(acc)
    results[model_name]["precision"].append(prec)
    results[model_name]["recall"].append(rec)
    results[model_name]["f1"].append(f1)
    results[model_name]["error_rate"].append(error_rate)

    for protected_attr, prefix in [
        ("gender", "gender"),
        ("age_group", "age"),
        ("intersection_group", "intersection"),
    ]:
        sensitive = fair_test[protected_attr]

        dp_diff = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
        di_ratio = demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive)
        tpr_gap = group_metric_gap(y_true, y_pred, sensitive, true_positive_rate)
        fpr_gap = group_metric_gap(y_true, y_pred, sensitive, false_positive_rate)
        fnr_gap = group_metric_gap(y_true, y_pred, sensitive, false_negative_rate)
        eo_diff = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)

        results[model_name][f"{prefix}_dp_diff"].append(dp_diff)
        results[model_name][f"{prefix}_di_ratio"].append(di_ratio)
        results[model_name][f"{prefix}_tpr_gap"].append(tpr_gap)
        results[model_name][f"{prefix}_fpr_gap"].append(fpr_gap)
        results[model_name][f"{prefix}_fnr_gap"].append(fnr_gap)
        results[model_name][f"{prefix}_eo_diff"].append(eo_diff)

def print_model_results(name, y_true, y_pred):
    """Prints a brief performance summary for a single model evaluation."""
    print(f"\n{name} Results")
    print("-" * 60)
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
    print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 3))
    print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 3))
    print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 3))
    print("Error rate:", round(1 - accuracy_score(y_true, y_pred), 3))

def print_confusion_by_group(model_name, y_true, y_pred, fair_data):
    """
    Prints confusion matrix counts broken down by gender, age_group,
    and intersection_group. Used for single-split detailed inspection.
    """
    print(f"\nCONFUSION MATRIX BREAKDOWN: {model_name}")
    print("=" * 80)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    print(f"Overall: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    temp = fair_data.copy()
    temp["actual"] = np.asarray(y_true)
    temp["predicted"] = np.asarray(y_pred)

    for group_col in ["gender", "age_group", "intersection_group"]:
        print(f"\nBy {group_col}:")
        for group in temp[group_col].unique():
            group_df = temp[temp[group_col] == group]
            tn, fp, fn, tp = confusion_matrix(
                group_df["actual"],
                group_df["predicted"],
                labels=[0, 1],
            ).ravel()
            print(f"  {group}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

def print_report_tables(results, title):
    """
    Prints four Markdown-formatted tables for a completed cross-validation run:
      Table 1  Predictive performance (accuracy, precision, recall, F1, error rate)
      Table 2  Demographic parity metrics (DP difference and DI ratio)
      Table 3  Error-rate parity metrics (TPR/FPR/EO gaps)
      Table 4  False negative rate gap (false rejection disparity)
    All values are reported as mean +- std across folds.
    """
    print(f"\n\n{title}")
    print("=" * 120)

    print("\nTABLE 1: Predictive Performance")
    print("=" * 120)
    print("| Model | Accuracy | Precision | Recall | F1-score | Error Rate |")
    print("|---|---:|---:|---:|---:|---:|")
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['accuracy'])} | "
            f"{mean_std(metrics['precision'])} | "
            f"{mean_std(metrics['recall'])} | "
            f"{mean_std(metrics['f1'])} | "
            f"{mean_std(metrics['error_rate'])} |"
        )

    print("\nTABLE 2: Demographic Parity Metrics")
    print("=" * 120)
    print("| Model | Gender DP Diff | Gender DI Ratio | Age DP Diff | Age DI Ratio | Intersection DP Diff | Intersection DI Ratio |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['gender_dp_diff'])} | "
            f"{mean_std(metrics['gender_di_ratio'])} | "
            f"{mean_std(metrics['age_dp_diff'])} | "
            f"{mean_std(metrics['age_di_ratio'])} | "
            f"{mean_std(metrics['intersection_dp_diff'])} | "
            f"{mean_std(metrics['intersection_di_ratio'])} |"
        )

    print("\nTABLE 3: Error-Rate Parity Metrics")
    print("=" * 120)
    print("| Model | Gender TPR Gap | Gender FPR Gap | Gender EO Diff | Age TPR Gap | Age FPR Gap | Age EO Diff | Intersection TPR Gap | Intersection FPR Gap | Intersection EO Diff |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['gender_tpr_gap'])} | "
            f"{mean_std(metrics['gender_fpr_gap'])} | "
            f"{mean_std(metrics['gender_eo_diff'])} | "
            f"{mean_std(metrics['age_tpr_gap'])} | "
            f"{mean_std(metrics['age_fpr_gap'])} | "
            f"{mean_std(metrics['age_eo_diff'])} | "
            f"{mean_std(metrics['intersection_tpr_gap'])} | "
            f"{mean_std(metrics['intersection_fpr_gap'])} | "
            f"{mean_std(metrics['intersection_eo_diff'])} |"
        )

    print("\nTABLE 4: False Rejection / FNR Gap")
    print("=" * 120)
    print("| Model | Gender FNR Gap | Age FNR Gap | Intersection FNR Gap |")
    print("|---|---:|---:|---:|")
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['gender_fnr_gap'])} | "
            f"{mean_std(metrics['age_fnr_gap'])} | "
            f"{mean_std(metrics['intersection_fnr_gap'])} |"
        )

def save_results_to_csv(results, filename):
    """
    Saves all cross-validated metrics to a CSV file with one row per model.
    Each metric appears as three columns: mean, std, and formatted mean±std string.
    """
    rows = []
    for model_name, metrics in results.items():
        row = {"model": model_name}
        for metric_name, values in metrics.items():
            row[f"{metric_name}_mean"] = np.mean(values)
            row[f"{metric_name}_std"] = np.std(values)
            row[f"{metric_name}_formatted"] = mean_std(values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(filename, index=False)
    print(f"\nSaved CSV: {filename}")
