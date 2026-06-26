import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc
from xgboost import XGBClassifier


GERMAN_DATA_FILE = "german.data"
OUTPUT_DIR = "graphs"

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
    """
    German Credit encodes sex inside the personal_status_sex column.

    A91 = male divorced/separated
    A92 = female divorced/separated/married
    A93 = male single
    A94 = male married/widowed
    A95 = female single
    """
    value = str(personal_status_sex).strip()

    if value in ["A91", "A93", "A94"]:
        return "male"

    if value in ["A92", "A95"]:
        return "female"

    return "unknown"


def load_german_no_sensitive():
    """
    Loads German Credit data and builds the no-sensitive feature set.

    Target:
        good credit = 1
        bad credit = 0

    Sensitive attributes:
        gender
        age_group
        intersection_group

    No-sensitive features:
        removes age and personal_status_sex.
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

    sensitive_df = df[["gender", "age_group", "intersection_group"]].copy()

    drop_cols = [
        "credit_risk",
        "target",
        "gender",
        "age_group",
        "intersection_group",
        "age",
        "personal_status_sex",
    ]

    X = df.drop(columns=drop_cols, errors="ignore")
    X = pd.get_dummies(X, drop_first=True)

    return X, y, sensitive_df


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


def plot_calibration_by_group(y_true, y_prob, group_values, group_name, output_path):
    plt.figure(figsize=(8, 6))

    colors = ["#0072B2", "#E69F00", "#CC79A7", "#56B4E9", "#000000"]
    markers = ["o", "s", "^", "D", "x"]

    for idx, group in enumerate(sorted(group_values.unique())):
        mask = group_values == group

        if mask.sum() < 20:
            continue

        prob_true, prob_pred = calibration_curve(
            y_true[mask],
            y_prob[mask],
            n_bins=6,
            strategy="quantile",
        )

        plt.plot(
            prob_pred,
            prob_true,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=2,
            label=f"{group} (n={mask.sum()})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#666666",
        linewidth=1.5,
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive rate")
    plt.title(f"German Credit: Calibration Curve by {group_name}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def plot_roc_by_group(y_true, y_prob, group_values, group_name, output_path):
    plt.figure(figsize=(8, 6))

    colors = ["#0072B2", "#E69F00", "#CC79A7", "#56B4E9", "#000000"]
    linestyles = ["-", "-", "-", "-", "-"]

    for idx, group in enumerate(sorted(group_values.unique())):
        mask = group_values == group

        if mask.sum() < 20:
            continue

        group_y = y_true[mask]
        group_prob = y_prob[mask]

        if group_y.nunique() < 2:
            print(f"Skipping ROC for {group_name}={group}: only one class present")
            continue

        fpr, tpr, _ = roc_curve(group_y, group_prob)
        group_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2,
            label=f"{group} AUC={group_auc:.3f} (n={mask.sum()})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#666666",
        linewidth=1.5,
        label="Random classifier",
    )

    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"German Credit: ROC Curve by {group_name}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, y, sensitive_df = load_german_no_sensitive()

    X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
        X,
        y,
        sensitive_df,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = make_xgb_model()
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]

    y_test = y_test.reset_index(drop=True)
    sens_test = sens_test.reset_index(drop=True)

    group_columns = {
        "gender": "Gender",
        "age_group": "Age Group",
        "intersection_group": "Intersection Group",
    }

    for col, label in group_columns.items():
        plot_calibration_by_group(
            y_true=y_test,
            y_prob=y_prob,
            group_values=sens_test[col],
            group_name=label,
            output_path=f"{OUTPUT_DIR}/german_xgb_no_sensitive_calibration_{col}.png",
        )

        plot_roc_by_group(
            y_true=y_test,
            y_prob=y_prob,
            group_values=sens_test[col],
            group_name=label,
            output_path=f"{OUTPUT_DIR}/german_xgb_no_sensitive_roc_{col}.png",
        )


if __name__ == "__main__":
    main()