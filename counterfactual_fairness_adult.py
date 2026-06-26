import os
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split


ADULT_DATA_FILE = "adult.data"
ADULT_TEST_FILE = "adult.test"

RESULTS_DIR = "results_adult"
GRAPHS_DIR = "graphs_adult"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]

DROP_ALWAYS = ["fnlwgt", "education"]


def load_adult_original():
    """
    Loads Adult Income using original features.
    This keeps direct sensitive attributes such as age and sex.
    Counterfactual fairness is tested on this original feature model.
    """
    train_df = pd.read_csv(
        ADULT_DATA_FILE,
        names=COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values="?",
    )

    test_df = pd.read_csv(
        ADULT_TEST_FILE,
        names=COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values="?",
        skiprows=1,
    )

    df = pd.concat([train_df, test_df], ignore_index=True)
    df = df.dropna().copy()

    df["income"] = df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    df["income_binary"] = (df["income"] == ">50K").astype(int)

    df["gender"] = df["sex"].str.strip().str.lower()
    df["age_group"] = df["age"].apply(lambda x: "under_30" if x < 30 else "30_plus")
    df["intersection_group"] = df["gender"] + "_" + df["age_group"]

    y = df["income_binary"]

    metadata_cols = [
        "income",
        "income_binary",
        "gender",
        "age_group",
        "intersection_group",
    ] + DROP_ALWAYS

    X_raw = df.drop(columns=metadata_cols, errors="ignore")

    return X_raw, y, df[["gender", "age_group", "intersection_group"]].copy()


def make_xgb_model():
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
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
    """
    Creates a simple sex counterfactual:
    Male becomes Female, Female becomes Male.
    """
    cf = X_raw.copy()

    cf["sex"] = cf["sex"].astype(str).str.strip()

    cf["sex"] = cf["sex"].replace({
        "Male": "Female",
        "Female": "Male",
    })

    return cf


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)

    X_raw, y, sensitive_df = load_adult_original()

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
        "dataset": "Adult Income",
        "counterfactual": "sex swapped male/female",
        "n_samples": len(result_df),
        "overall_flip_rate": result_df["prediction_flipped"].mean(),
        "mean_abs_probability_change": result_df["probability_change"].abs().mean(),
        "mean_signed_probability_change": result_df["probability_change"].mean(),
    }

    group_rows = []

    for group_col in ["gender", "age_group", "intersection_group"]:
        for group_value, group_df in result_df.groupby(group_col):
            group_rows.append({
                "dataset": "Adult Income",
                "counterfactual": "sex swapped male/female",
                "group_attribute": group_col,
                "group_value": group_value,
                "n_samples": len(group_df),
                "flip_rate": group_df["prediction_flipped"].mean(),
                "mean_abs_probability_change": group_df["probability_change"].abs().mean(),
                "mean_signed_probability_change": group_df["probability_change"].mean(),
            })

    summary_df = pd.DataFrame([overall_summary])
    group_summary_df = pd.DataFrame(group_rows)

    sample_output_path = f"{RESULTS_DIR}/adult_counterfactual_fairness_samples.csv"
    summary_output_path = f"{RESULTS_DIR}/adult_counterfactual_fairness_summary.csv"
    group_output_path = f"{RESULTS_DIR}/adult_counterfactual_fairness_by_group.csv"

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
    plt.title("Adult Income: Counterfactual Prediction Flip Rate by Intersection Group")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    graph_output_path = f"{GRAPHS_DIR}/adult_counterfactual_flip_rates.png"
    plt.savefig(graph_output_path, dpi=300)
    plt.close()

    print(f"Saved: {graph_output_path}")


if __name__ == "__main__":
    main()