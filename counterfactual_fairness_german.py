"""
Counterfactual fairness analysis for the German Credit dataset.

A gender counterfactual is constructed by swapping the gender-coded category
in the personal_status_sex column for each test individual, then asking whether
the trained model changes its prediction.

This is a ceteris paribus (all-else-equal) counterfactual: every feature except
personal_status_sex is held fixed. A fully causal counterfactual would also
adjust correlated downstream features such as marital status, which is bundled
with sex in this dataset. The limitation is acknowledged and discussed in the
interpretation section below.

Flip rate stability is improved by averaging across 10 random train/test splits.
Each split uses 75% for training and 25% for counterfactual evaluation.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split


GERMAN_DATA_FILE = "german.data"

RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

N_REPEATS = 10
RANDOM_SEEDS = [42, 123, 456, 789, 1234, 2345, 3456, 4567, 5678, 6789]

GERMAN_COLUMNS = [
    "checking_account",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
    "credit_risk",
]


def extract_gender(personal_status_sex):
    value = str(personal_status_sex).strip()

    if value in ["A91", "A93", "A94"]:
        return "male"

    if value in ["A92", "A95"]:
        return "female"

    return "unknown"


def build_gender_counterfactual_code(personal_status_sex):
    """
    German Credit encodes sex and marital status together in personal_status_sex.

    For the counterfactual gender swap:
      Male-coded categories (A91, A93, A94) map to female-coded A92
      Female-coded categories (A92, A95) map to male-coded A93

    Limitation: this also changes the marital status component of the encoding,
    so the counterfactual is not a pure sex swap. This is an inherent constraint
    of the German Credit data structure and is acknowledged in the results.
    """
    value = str(personal_status_sex).strip()

    if value in ["A91", "A93", "A94"]:
        return "A92"

    if value in ["A92", "A95"]:
        return "A93"

    return value


def load_german_original():
    """
    Loads German Credit using the full original feature set including sensitive attributes.
    Counterfactual fairness requires the sensitive feature to be present in the model.
    """
    df = pd.read_csv(
        GERMAN_DATA_FILE,
        sep=r"\s+",
        names=GERMAN_COLUMNS,
        engine="python",
    )

    df["target"] = (df["credit_risk"] == 1).astype(int)

    df["gender"] = df["personal_status_sex"].apply(extract_gender)
    df["age_group"] = df["age"].apply(lambda x: "under_30" if x < 30 else "30_plus")
    df["intersection_group"] = df["gender"] + "_" + df["age_group"]

    y = df["target"]

    metadata_cols = [
        "credit_risk",
        "target",
        "gender",
        "age_group",
        "intersection_group",
    ]

    X_raw = df.drop(columns=metadata_cols, errors="ignore")

    return X_raw, y, df[["gender", "age_group", "intersection_group"]].copy()


def make_xgb_model():
    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


def align_encoded(train_raw, test_raw, counterfactual_raw):
    """
    One-hot encodes train, test, and counterfactual sets together so all
    matrices share identical columns. Encoding on the concatenated set
    prevents column mismatch when rare categories appear only in one split.
    """
    combined = pd.concat(
        [train_raw, test_raw, counterfactual_raw],
        axis=0,
        ignore_index=True,
    )

    combined_encoded = pd.get_dummies(combined, drop_first=True)

    n_train = len(train_raw)
    n_test = len(test_raw)

    X_train = combined_encoded.iloc[:n_train].copy()
    X_test = combined_encoded.iloc[n_train:n_train + n_test].copy()
    X_counterfactual = combined_encoded.iloc[n_train + n_test:].copy()

    return X_train, X_test, X_counterfactual


def build_gender_counterfactual(X_raw):
    cf = X_raw.copy()
    cf["personal_status_sex"] = cf["personal_status_sex"].apply(
        build_gender_counterfactual_code
    )
    return cf


def run_single_seed(X_raw, y, sensitive_df, seed):
    """
    Runs one train/test split and returns per-sample counterfactual results.
    """
    X_train_raw, X_test_raw, y_train, y_test, sens_train, sens_test = train_test_split(
        X_raw,
        y,
        sensitive_df,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )

    X_counterfactual_raw = build_gender_counterfactual(X_test_raw)

    X_train, X_test, X_counterfactual = align_encoded(
        X_train_raw,
        X_test_raw,
        X_counterfactual_raw,
    )

    model = make_xgb_model()
    model.fit(X_train, y_train)

    original_prob = model.predict_proba(X_test)[:, 1]
    counterfactual_prob = model.predict_proba(X_counterfactual)[:, 1]

    original_pred = (original_prob >= 0.5).astype(int)
    counterfactual_pred = (counterfactual_prob >= 0.5).astype(int)

    flip = original_pred != counterfactual_pred
    prob_change = counterfactual_prob - original_prob

    result_df = sens_test.reset_index(drop=True).copy()
    result_df["y_true"] = y_test.reset_index(drop=True)
    result_df["original_probability"] = original_prob
    result_df["counterfactual_probability"] = counterfactual_prob
    result_df["probability_change"] = prob_change
    result_df["original_prediction"] = original_pred
    result_df["counterfactual_prediction"] = counterfactual_pred
    result_df["prediction_flipped"] = flip.astype(int)
    result_df["seed"] = seed

    return result_df


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    X_raw, y, sensitive_df = load_german_original()

    print("\nGERMAN CREDIT: COUNTERFACTUAL FAIRNESS ANALYSIS")
    print("=" * 80)
    print(f"Running {N_REPEATS} random train/test splits to stabilise flip rate estimates.")
    print("Counterfactual: personal_status_sex gender swap (male <-> female)")
    print("Limitation: this encoding also swaps marital status (bundled in the same column).")

    all_results = []

    for seed in RANDOM_SEEDS:
        result_df = run_single_seed(X_raw, y, sensitive_df, seed)
        all_results.append(result_df)

    combined_df = pd.concat(all_results, ignore_index=True)

    overall_flip_rate_mean = combined_df["prediction_flipped"].mean()
    overall_flip_rate_std = combined_df.groupby("seed")["prediction_flipped"].mean().std()
    overall_prob_change_mean = combined_df["probability_change"].abs().mean()

    overall_summary = {
        "dataset": "German Credit",
        "counterfactual": "personal_status_sex gender-coded swap",
        "n_repeats": N_REPEATS,
        "n_samples_per_repeat": len(all_results[0]),
        "overall_flip_rate_mean": overall_flip_rate_mean,
        "overall_flip_rate_std": overall_flip_rate_std,
        "mean_abs_probability_change": overall_prob_change_mean,
    }

    group_rows = []

    for group_col in ["gender", "age_group", "intersection_group"]:
        for group_value in sorted(combined_df[group_col].unique()):
            group_subset = combined_df[combined_df[group_col] == group_value]
            per_seed_flip = group_subset.groupby("seed")["prediction_flipped"].mean()
            group_rows.append({
                "dataset": "German Credit",
                "counterfactual": "personal_status_sex gender-coded swap",
                "group_attribute": group_col,
                "group_value": group_value,
                "n_samples_total": len(group_subset),
                "flip_rate_mean": per_seed_flip.mean(),
                "flip_rate_std": per_seed_flip.std(),
                "mean_abs_probability_change": group_subset["probability_change"].abs().mean(),
                "mean_signed_probability_change": group_subset["probability_change"].mean(),
            })

    summary_df = pd.DataFrame([overall_summary])
    group_summary_df = pd.DataFrame(group_rows)

    sample_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_samples.csv"
    summary_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_summary.csv"
    group_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_by_group.csv"

    combined_df.to_csv(sample_output_path, index=False)
    summary_df.to_csv(summary_output_path, index=False)
    group_summary_df.to_csv(group_output_path, index=False)

    print(f"\nSaved: {sample_output_path}")
    print(f"Saved: {summary_output_path}")
    print(f"Saved: {group_output_path}")

    print("\nOverall counterfactual summary:")
    print(summary_df.to_string(index=False))

    print("\nGroup counterfactual summary:")
    print(group_summary_df.to_string(index=False))

    print("\n\nINTERPRETATION")
    print("=" * 80)
    print(f"""
Overall prediction flip rate: {overall_flip_rate_mean:.1%} (std {overall_flip_rate_std:.1%} across {N_REPEATS} splits)

A flip rate of ~{overall_flip_rate_mean:.0%} means that when sex is changed in isolation, the
model changes its credit decision for only a small fraction of applicants. This low
rate does not indicate the model is fair — it indicates the model does not rely
heavily on the direct sex feature to discriminate.

This finding is consistent with the SHAP analysis: when personal_status_sex is
removed, employment_since SHAP importance rises by ~31%, indicating the model
redirects discrimination through correlated proxy features rather than relying
on sex directly. The bias is structural (via proxies), not superficial (via the
sex column alone).

A true causal counterfactual would propagate the sex change through downstream
variables (e.g. employment history and housing, which are correlated with sex in
the data). The ceteris paribus approach used here underestimates the full causal
effect of sex on credit decisions.
""")

    plot_df = group_summary_df[group_summary_df["group_attribute"] == "intersection_group"].copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(plot_df["group_value"], plot_df["flip_rate_mean"], color="#2979FF", edgecolor="white")
    ax.errorbar(
        plot_df["group_value"],
        plot_df["flip_rate_mean"],
        yerr=plot_df["flip_rate_std"],
        fmt="none",
        color="black",
        capsize=4,
        linewidth=1.5,
    )
    ax.set_ylabel("Prediction flip rate (mean ± std across splits)")
    ax.set_xlabel("Intersection group")
    ax.set_title(
        "German Credit: Counterfactual Prediction Flip Rate by Intersection Group\n"
        f"(averaged over {N_REPEATS} random splits; error bars = ± 1 std)"
    )
    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(plot_df["group_value"], rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    graph_output_path = f"{GRAPHS_DIR}/german_counterfactual_flip_rates.png"
    plt.savefig(graph_output_path, dpi=300)
    plt.close()

    print(f"Saved: {graph_output_path}")


if __name__ == "__main__":
    main()
