"""
Metric computation, aggregation, and reporting for the bias detection pipeline.

Covers two categories of metrics:
  Predictive performance  : accuracy, precision, recall, F1, ROC-AUC, error rate
  Fairness metrics        : demographic parity difference/ratio, equalized odds
                            difference, TPR/FPR/FNR gap per protected attribute

Protected attributes are configurable via the protected_attrs parameter accepted
by all public functions. Each entry is a (column_name, prefix) tuple where
column_name is the DataFrame column and prefix is used for CSV/print keys.

Default (German Credit):
    [("gender", "gender"), ("age_group", "age"), ("intersection_group", "intersection")]

Adult Income adds race:
    [...default..., ("race_group", "race")]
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
    roc_auc_score,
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

DEFAULT_PROTECTED_ATTRS = [
    ("gender", "gender"),
    ("age_group", "age"),
    ("intersection_group", "intersection"),
]

FAIRNESS_METRICS = ["dp_diff", "di_ratio", "tpr_gap", "fpr_gap", "fnr_gap", "eo_diff"]


def safe_precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)

def safe_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)

def safe_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0)

def mean_std(values):
    """Formats a list of fold-level values as 'mean ± std' to 3 decimal places."""
    arr = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
    if not arr:
        return "N/A"
    return f"{np.mean(arr):.3f} ± {np.std(arr):.3f}"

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

def empty_metric_store(model_names, protected_attrs=None):
    """
    Initialises a dictionary of empty lists for every tracked metric,
    keyed by model name. Fold results are appended during CV.
    Protected attributes determine which fairness metric keys are created.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    results = {}
    for model_name in model_names:
        results[model_name] = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "roc_auc": [],
            "error_rate": [],
        }
        for _, prefix in protected_attrs:
            for metric in FAIRNESS_METRICS:
                results[model_name][f"{prefix}_{metric}"] = []
    return results

def append_metric_dict(results, model_name, y_true, y_pred, fair_test, y_prob=None, protected_attrs=None):
    """
    Computes all predictive and fairness metrics for one fold and appends
    them to the corresponding lists in results[model_name].

    y_prob is optional. When provided, ROC-AUC is computed from probability scores.
    When None (e.g. for Fairlearn constrained models), AUC is recorded as NaN.

    protected_attrs controls which columns in fair_test are evaluated.
    The Disparate Impact Ratio threshold of 0.8 is the standard legal benchmark
    used to identify potential adverse impact under the 80% rule.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    error_rate = 1 - acc

    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            auc = float("nan")
    else:
        auc = float("nan")

    results[model_name]["accuracy"].append(acc)
    results[model_name]["precision"].append(prec)
    results[model_name]["recall"].append(rec)
    results[model_name]["f1"].append(f1)
    results[model_name]["roc_auc"].append(auc)
    results[model_name]["error_rate"].append(error_rate)

    for protected_attr, prefix in protected_attrs:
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

    for group_col in fair_data.columns:
        print(f"\nBy {group_col}:")
        for group in temp[group_col].unique():
            group_df = temp[temp[group_col] == group]
            tn, fp, fn, tp = confusion_matrix(
                group_df["actual"],
                group_df["predicted"],
                labels=[0, 1],
            ).ravel()
            print(f"  {group}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

def print_report_tables(results, title, protected_attrs=None):
    """
    Prints four Markdown-formatted tables for a completed cross-validation run.
    Table 1  Predictive performance (accuracy, ROC-AUC, precision, recall, F1, error rate)
    Table 2  Demographic parity metrics (DP difference and DI ratio) per protected attribute
    Table 3  Error-rate parity metrics (TPR/FPR/EO gaps) per protected attribute
    Table 4  False negative rate gap per protected attribute
    All values are reported as mean ± std across folds.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print(f"\n\n{title}")
    print("=" * 120)

    print("\nTABLE 1: Predictive Performance")
    print("=" * 120)
    print("| Model | Accuracy | ROC-AUC | Precision | Recall | F1-score | Error Rate |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['accuracy'])} | "
            f"{mean_std(metrics['roc_auc'])} | "
            f"{mean_std(metrics['precision'])} | "
            f"{mean_std(metrics['recall'])} | "
            f"{mean_std(metrics['f1'])} | "
            f"{mean_std(metrics['error_rate'])} |"
        )

    print("\nTABLE 2: Demographic Parity Metrics")
    print("=" * 120)
    dp_header = " | ".join(
        f"{col.replace('_', ' ').title()} DP Diff | {col.replace('_', ' ').title()} DI Ratio"
        for _, col in [(a, p) for a, p in protected_attrs]
    )
    print(f"| Model | {dp_header} |")
    print("|---|" + "---:|---:|" * len(protected_attrs))
    for model_name, metrics in results.items():
        row = f"| {model_name} | "
        for _, prefix in protected_attrs:
            row += f"{mean_std(metrics[f'{prefix}_dp_diff'])} | "
            row += f"{mean_std(metrics[f'{prefix}_di_ratio'])} | "
        print(row)

    print("\nTABLE 3: Error-Rate Parity Metrics")
    print("=" * 120)
    eo_header = " | ".join(
        f"{col.replace('_', ' ').title()} TPR Gap | {col.replace('_', ' ').title()} FPR Gap | {col.replace('_', ' ').title()} EO Diff"
        for _, col in [(a, p) for a, p in protected_attrs]
    )
    print(f"| Model | {eo_header} |")
    print("|---|" + "---:|---:|---:|" * len(protected_attrs))
    for model_name, metrics in results.items():
        row = f"| {model_name} | "
        for _, prefix in protected_attrs:
            row += f"{mean_std(metrics[f'{prefix}_tpr_gap'])} | "
            row += f"{mean_std(metrics[f'{prefix}_fpr_gap'])} | "
            row += f"{mean_std(metrics[f'{prefix}_eo_diff'])} | "
        print(row)

    print("\nTABLE 4: False Rejection / FNR Gap")
    print("=" * 120)
    fnr_header = " | ".join(
        f"{col.replace('_', ' ').title()} FNR Gap"
        for _, col in [(a, p) for a, p in protected_attrs]
    )
    print(f"| Model | {fnr_header} |")
    print("|---|" + "---:|" * len(protected_attrs))
    for model_name, metrics in results.items():
        row = f"| {model_name} | "
        for _, prefix in protected_attrs:
            row += f"{mean_std(metrics[f'{prefix}_fnr_gap'])} | "
        print(row)

def print_fairness_conflict_analysis(results, protected_attrs=None):
    """
    Surfaces two types of fairness metric conflict rooted in Chouldechova's
    impossibility theorem:

    1. Within-attribute DP vs EO conflict: enforcing DP typically worsens EO
       on the SAME protected attribute, because when base rates differ across
       groups, equalising prediction rates forces error rates to diverge.

    2. Cross-attribute DP conflict: constraining one attribute's DP often
       worsens DP on OTHER attributes. Fairness constraints are not free —
       pushing one dimension into balance pulls another out.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print("\n\nFAIRNESS METRIC CONFLICT ANALYSIS (Chouldechova's Impossibility Theorem)")
    print("=" * 120)
    print("""
When base rates differ between groups, no classifier can simultaneously satisfy
demographic parity and equalized odds. The tables below show this empirically.
""")

    # --- Part 1: within-attribute DP vs EO ---
    print("PART 1: Within-Attribute DP vs EO Conflict")
    print("-" * 120)

    for _, prefix in protected_attrs:
        attr_label = prefix.replace("_", " ").title()
        print(f"\n{attr_label} — DP Difference vs Equalized Odds Difference:")
        print(f"| Model | {attr_label} DP Diff | {attr_label} EO Diff | Conflict? |")
        print("|---|---:|---:|---:|")

        rows = []
        for model_name, metrics in results.items():
            dp_vals = [v for v in metrics[f"{prefix}_dp_diff"] if not np.isnan(v)]
            eo_vals = [v for v in metrics[f"{prefix}_eo_diff"] if not np.isnan(v)]
            if not dp_vals or not eo_vals:
                continue
            dp_mean = np.mean(dp_vals)
            eo_mean = np.mean(eo_vals)
            rows.append((model_name, dp_mean, eo_mean))

        if not rows:
            continue

        baseline_dp = np.mean([r[1] for r in rows[:6]])
        baseline_eo = np.mean([r[2] for r in rows[:6]])

        for model_name, dp_mean, eo_mean in rows:
            dp_improved = dp_mean < baseline_dp * 0.7
            eo_worsened = eo_mean > baseline_eo * 1.3
            conflict = "YES — DP improved, EO worsened" if (dp_improved and eo_worsened) else ""
            print(f"| {model_name} | {dp_mean:.3f} | {eo_mean:.3f} | {conflict} |")

    # --- Part 2: cross-attribute DP conflict ---
    if len(protected_attrs) < 2:
        return

    print("\n\nPART 2: Cross-Attribute DP Conflict")
    print("-" * 120)
    print("""
Mitigation models constrain fairness on ONE attribute. This table shows how
DP Difference changes across ALL attributes, revealing that fixing one often
worsens another — a direct empirical demonstration of the impossibility theorem.
""")

    mitigation_keywords = [
        "fairlearn", "thresholdoptimizer", "threshold", "exponentiatedgradient"
    ]
    mitigation_models = {
        name: metrics for name, metrics in results.items()
        if any(k in name.lower() for k in mitigation_keywords)
    }

    if not mitigation_models:
        return

    # Find a standard model to use as baseline (first LR baseline)
    baseline_model = None
    baseline_metrics = None
    for name, metrics in results.items():
        if "logistic regression baseline" in name.lower() or (
            "logistic regression" in name.lower() and "no-sensitive" not in name.lower()
            and "proxy" not in name.lower() and "fairlearn" not in name.lower()
        ):
            baseline_model = name
            baseline_metrics = metrics
            break

    if baseline_metrics is None:
        return

    header = "Model | " + " | ".join(
        f"{p.replace('_',' ').title()} DP Diff" for _, p in protected_attrs
    )
    print(f"| {header} |")
    print("|---|" + "---:|" * len(protected_attrs))

    # Print baseline for reference
    baseline_row = f"| **{baseline_model}** (baseline) | "
    for _, prefix in protected_attrs:
        dp_vals = [v for v in baseline_metrics[f"{prefix}_dp_diff"] if not np.isnan(v)]
        baseline_row += f"{np.mean(dp_vals):.3f} | " if dp_vals else "N/A | "
    print(baseline_row)

    for model_name, metrics in mitigation_models.items():
        row = f"| {model_name} | "
        for _, prefix in protected_attrs:
            dp_vals = [v for v in metrics[f"{prefix}_dp_diff"] if not np.isnan(v)]
            if not dp_vals:
                row += "N/A | "
                continue
            dp_mean = np.mean(dp_vals)
            # Compare to baseline
            base_dp_vals = [v for v in baseline_metrics[f"{prefix}_dp_diff"] if not np.isnan(v)]
            base_dp = np.mean(base_dp_vals) if base_dp_vals else np.nan
            if not np.isnan(base_dp):
                change = dp_mean - base_dp
                arrow = " ↓" if change < -0.02 else (" ↑" if change > 0.02 else "")
                row += f"{dp_mean:.3f}{arrow} | "
            else:
                row += f"{dp_mean:.3f} | "
        print(row)

    print("\n↓ = improved vs baseline  ↑ = worsened vs baseline")

def save_results_to_csv(results, filename):
    """
    Saves all cross-validated metrics to a CSV file with one row per model.
    Each metric appears as three columns: mean, std, and formatted mean±std string.
    The protected attribute keys are written dynamically from whatever is in results.
    """
    rows = []
    for model_name, metrics in results.items():
        row = {"model": model_name}
        for metric_name, values in metrics.items():
            clean = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
            row[f"{metric_name}_mean"] = np.mean(clean) if clean else float("nan")
            row[f"{metric_name}_std"] = np.std(clean) if clean else float("nan")
            row[f"{metric_name}_formatted"] = mean_std(values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(filename, index=False)
    print(f"\nSaved CSV: {filename}")
