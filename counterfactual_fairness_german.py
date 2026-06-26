import os
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split


GERMAN_DATA_FILE = "german.data"

RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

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
    German Credit encodes sex and marital status together.

    For a simple counterfactual test:
    - male-coded categories are mapped to a common female-coded category A92
    - female-coded categories are mapped to a common male-coded category A93

    This is not a perfect causal counterfactual because marital status is bundled
    with sex in the original dataset, but it is useful as a first sensitivity test.
    """
    value = str(personal_status_sex).strip()

    if value in ["A91", "A93", "A94"]:
        return "A92"

    if value in ["A92", "A95"]:
        return "A93"

    return value


def load_german_original():
    """
    Loads German Credit using original features.
    This keeps direct sensitive attributes such as age and personal_status_sex.
    Counterfactual fairness is tested on this original feature model.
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
    One-hot encodes train, test, and counterfactual sets together
    so all matrices have matching columns.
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


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    X_raw, y, sensitive_df = load_german_original()

    X_train_raw, X_test_raw, y_train, y_test, sens_train, sens_test = train_test_split(
        X_raw,
        y,
        sensitive_df,
        test_size=0.25,
        random_state=42,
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

    overall_summary = {
        "dataset": "German Credit",
        "counterfactual": "personal_status_sex gender-coded swap",
        "n_samples": len(result_df),
        "overall_flip_rate": result_df["prediction_flipped"].mean(),
        "mean_abs_probability_change": result_df["probability_change"].abs().mean(),
        "mean_signed_probability_change": result_df["probability_change"].mean(),
    }

    group_rows = []

    for group_col in ["gender", "age_group", "intersection_group"]:
        for group_value, group_df in result_df.groupby(group_col):
            group_rows.append({
                "dataset": "German Credit",
                "counterfactual": "personal_status_sex gender-coded swap",
                "group_attribute": group_col,
                "group_value": group_value,
                "n_samples": len(group_df),
                "flip_rate": group_df["prediction_flipped"].mean(),
                "mean_abs_probability_change": group_df["probability_change"].abs().mean(),
                "mean_signed_probability_change": group_df["probability_change"].mean(),
            })

    summary_df = pd.DataFrame([overall_summary])
    group_summary_df = pd.DataFrame(group_rows)

    sample_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_samples.csv"
    summary_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_summary.csv"
    group_output_path = f"{RESULTS_DIR}/german_counterfactual_fairness_by_group.csv"

    result_df.to_csv(sample_output_path, index=False)
    summary_df.to_csv(summary_output_path, index=False)
    group_summary_df.to_csv(group_output_path, index=False)

    print(f"Saved: {sample_output_path}")
    print(f"Saved: {summary_output_path}")
    print(f"Saved: {group_output_path}")

    print("\nOverall counterfactual summary:")
    print(summary_df)

    print("\nGroup counterfactual summary:")
    print(group_summary_df)

    plot_df = group_summary_df[group_summary_df["group_attribute"] == "intersection_group"].copy()

    plt.figure(figsize=(10, 6))
    plt.bar(plot_df["group_value"], plot_df["flip_rate"])
    plt.ylabel("Prediction flip rate")
    plt.xlabel("Intersection group")
    plt.title("German Credit: Counterfactual Prediction Flip Rate by Intersection Group")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    graph_output_path = f"{GRAPHS_DIR}/german_counterfactual_flip_rates.png"
    plt.savefig(graph_output_path, dpi=300)
    plt.close()

    print(f"Saved: {graph_output_path}")


if __name__ == "__main__":
    main()