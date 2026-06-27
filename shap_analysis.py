"""
SHAP-based explainability analysis for XGBoost and LightGBM models.

Three analysis types are provided:
  Global importance    : top-N features by mean absolute SHAP value
  Group-wise SHAP      : per-group mean SHAP values across protected attributes
  Feature comparison   : side-by-side importance across baseline/no-sensitive/
                         proxy-reduced feature sets

All plots are saved to graphs/ as PNG files.
All numeric outputs are saved to results/ as CSV files.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE
from models import make_xgb, make_xgb_tuned_proxy, make_lgbm_tuned
from metrics import print_model_results, DEFAULT_PROTECTED_ATTRS


GRAPH_DIR = "graphs"
RESULT_DIR = "results"

BLUE   = "#2979FF"
ORANGE = "#FF6D00"
GREEN  = "#00C853"
PURPLE = "#AA00FF"
GROUP_COLOURS = [BLUE, ORANGE, GREEN, PURPLE]

def _result_path_from_graph_path(graph_path):
    """
    Converts a graph output path into the matching result output path.
    """
    if graph_path.startswith("graphs_adult/"):
        return graph_path.replace("graphs_adult/", "results_adult/")
    return graph_path.replace("graphs/", "results/")

def _shap_bar(shap_importance, model_name, output_path, top_n=15):
    """
    Saves a clean horizontal bar chart of the top-N features ranked by
    mean absolute SHAP value. Features are sorted ascending so the most
    important feature appears at the top of the chart.
    """
    top = shap_importance.head(top_n).copy().sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color=BLUE, edgecolor="white", height=0.7)
    ax.set_xlabel("Mean |SHAP value|  (average impact on prediction)", fontsize=11)
    ax.set_title(f"Top {top_n} Most Influential Features\n{model_name}", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

def _shap_comparison_bar(importance_dict, output_path, top_n=12):
    """
    Side-by-side grouped bar chart comparing SHAP feature importance across
    multiple model variants (baseline, no-sensitive, proxy-reduced).
    The feature ordering is determined by the first model in importance_dict.
    """
    labels = list(importance_dict.keys())
    first_top = importance_dict[labels[0]].head(top_n)["feature"].tolist()

    x = np.arange(len(first_top))
    width = 0.8 / len(labels)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (label, df) in enumerate(importance_dict.items()):
        vals = (
            df.set_index("feature")
            .reindex(first_top)["mean_abs_shap"]
            .fillna(0)
            .values
        )
        ax.bar(x + i * width, vals, width, label=label,
               color=GROUP_COLOURS[i % len(GROUP_COLOURS)], edgecolor="white")

    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(first_top, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Mean |SHAP value|", fontsize=11)
    ax.set_title("SHAP Feature Importance: Baseline vs No-Sensitive vs Proxy-Reduced",
                 fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")

def run_xgb_shap_analysis(model_name, X_data, y_data, output_prefix, tuned=False):
    """
    Trains an XGBoost model on an 80% split, computes SHAP values on the
    held-out 20%, and saves a bar chart and CSV of global feature importance.

    Parameters
    ----------
    model_name     : display name used in plot titles and console output
    X_data         : encoded feature matrix
    y_data         : binary target vector
    output_prefix  : file path prefix for saved PNG and CSV
    tuned          : if True, uses make_xgb_tuned_proxy() instead of make_xgb()
    """
    print(f"\nRunning SHAP analysis for: {model_name}")
    print("-" * 80)

    X_train_shap, X_test_shap, y_train_shap, y_test_shap = train_test_split(
        X_data, y_data,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_data,
    )

    shap_model = make_xgb_tuned_proxy() if tuned else make_xgb()
    shap_model.fit(X_train_shap, y_train_shap)
    y_pred_shap = shap_model.predict(X_test_shap)

    print_model_results(f"{model_name} - SHAP model check", y_test_shap, y_pred_shap)

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_test_shap)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": X_test_shap.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False)

    bar_path = f"{output_prefix}_shap_importance.png"
    _shap_bar(shap_importance, model_name, bar_path)

    csv_path = _result_path_from_graph_path(f"{output_prefix}_shap_importance.csv")
    shap_importance.to_csv(csv_path, index=False)

    print(f"\nTop 15 SHAP features for {model_name}:")
    print(shap_importance.head(15).to_string(index=False))
    print(f"\n  Saved: {bar_path}")

    return shap_importance

def run_lgbm_shap_analysis(model_name, X_data, y_data, output_prefix):
    """
    Trains a tuned LightGBM model on an 80% split, computes SHAP values on
    the held-out 20%, and saves a bar chart and CSV of global feature importance.

    LightGBM's TreeExplainer returns a list of SHAP arrays for each class;
    the class-1 (approved) array is used for the importance ranking.
    """
    print(f"\nRunning SHAP analysis for: {model_name}")
    print("-" * 80)

    X_train_shap, X_test_shap, y_train_shap, y_test_shap = train_test_split(
        X_data, y_data,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_data,
    )

    shap_model = make_lgbm_tuned()
    shap_model.fit(X_train_shap, y_train_shap)
    y_pred_shap = shap_model.predict(X_test_shap)

    print_model_results(f"{model_name} - SHAP model check", y_test_shap, y_pred_shap)

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_test_shap)

    # TreeExplainer returns [class_0_array, class_1_array] for binary classifiers
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": X_test_shap.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False)

    bar_path = f"{output_prefix}_shap_importance.png"
    _shap_bar(shap_importance, model_name, bar_path)

    csv_path = _result_path_from_graph_path(f"{output_prefix}_shap_importance.csv")
    shap_importance.to_csv(csv_path, index=False)

    print(f"\nTop 15 SHAP features for {model_name}:")
    print(shap_importance.head(15).to_string(index=False))
    print(f"\n  Saved: {bar_path}")

    return shap_importance

def run_groupwise_shap_analysis(
    model_name,
    X_data,
    y_data,
    fair_data,
    output_prefix,
    tuned=False,
    top_n=10,
    protected_attrs=None,
):
    """
    Trains on the full dataset and computes SHAP values across all 1000 rows
    to produce stable group-level estimates even for small subgroups.

    For each protected attribute (gender, age_group, intersection_group),
    the mean SHAP value is computed per group for the top-N globally important
    features. Results are saved as grouped bar charts and CSV files.

    Using the full dataset for group-wise SHAP avoids the instability that arises
    when intersectional subgroups (e.g. female_under_30, n=171) are further split
    by an 80/20 train-test partition.
    """
    if protected_attrs is None:
        protected_attrs = DEFAULT_PROTECTED_ATTRS

    print(f"\nRunning group-wise SHAP analysis for: {model_name}")
    print(f"  Training on full dataset ({len(X_data)} rows) for stable group estimates")
    print("-" * 80)

    shap_model = make_xgb_tuned_proxy() if tuned else make_xgb()
    shap_model.fit(X_data, y_data)

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_data)

    shap_df = pd.DataFrame(shap_values, columns=X_data.columns, index=X_data.index)
    abs_shap_df = shap_df.abs()

    global_importance = pd.DataFrame({
        "feature": X_data.columns,
        "mean_abs_shap": abs_shap_df.mean(axis=0).values,
    }).sort_values(by="mean_abs_shap", ascending=False)

    top_features = global_importance.head(top_n)["feature"].tolist()

    print(f"\nTop {top_n} features used for group-wise SHAP comparison:")
    for i, feature in enumerate(top_features, start=1):
        print(f"  {i}. {feature}")

    all_group_results = []

    for protected_attr, _ in protected_attrs:
        rows = []
        for group_value in sorted(fair_data[protected_attr].unique()):
            group_mask = fair_data[protected_attr] == group_value
            for feature in top_features:
                rows.append({
                    "protected_attribute": protected_attr,
                    "group": group_value,
                    "feature": feature,
                    "mean_shap": shap_df.loc[group_mask, feature].mean(),
                    "mean_abs_shap": abs_shap_df.loc[group_mask, feature].mean(),
                    "n_samples": int(group_mask.sum()),
                })

        group_result = pd.DataFrame(rows)
        csv_name = _result_path_from_graph_path(
            f"{output_prefix}_groupwise_shap_{protected_attr}.csv"
        )
        group_result.to_csv(csv_name, index=False)
        all_group_results.append(group_result)

        pivot = group_result.pivot(index="feature", columns="group", values="mean_shap").round(4)
        n_per_group = group_result.groupby("group")["n_samples"].first().to_dict()
        print(f"\nGroup-wise SHAP - {protected_attr}  (n: {n_per_group})")
        print(pivot)
        print(f"  Saved: {csv_name}")

    combined_group_results = pd.concat(all_group_results, ignore_index=True)
    combined_csv = _result_path_from_graph_path(
        f"{output_prefix}_groupwise_shap_all.csv"
    )
    combined_group_results.to_csv(combined_csv, index=False)
    print(f"\n  Saved combined: {combined_csv}")

    for protected_attr, _ in protected_attrs:
        subset = combined_group_results[
            combined_group_results["protected_attribute"] == protected_attr
        ]
        _plot_groupwise_bar(subset, top_features, model_name, protected_attr, output_prefix)

    return combined_group_results

def _plot_groupwise_bar(df, top_features, model_name, protected_attr, output_prefix):
    """
    Saves a grouped bar chart showing mean SHAP values per feature for each
    demographic group. Bars above zero indicate features pushing toward approval;
    bars below zero indicate features pushing toward denial.
    """
    groups = sorted(df["group"].unique())
    x = np.arange(len(top_features))
    width = 0.8 / len(groups)

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, group in enumerate(groups):
        vals = (
            df[df["group"] == group]
            .set_index("feature")
            .reindex(top_features)["mean_shap"]
            .fillna(0)
            .values
        )
        n = int(df[df["group"] == group]["n_samples"].iloc[0])
        ax.bar(x + i * width, vals, width,
               label=f"{group} (n={n})",
               color=GROUP_COLOURS[i % len(GROUP_COLOURS)],
               edgecolor="white")

    ax.set_xticks(x + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(top_features, rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Mean SHAP value\n(positive = pushes toward approval)", fontsize=10)
    ax.set_title(
        f"Mean SHAP Values by {protected_attr.replace('_', ' ').title()}\n{model_name}",
        fontsize=12, fontweight="bold"
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9)
    plt.tight_layout()

    out = f"{output_prefix}_groupwise_{protected_attr}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
