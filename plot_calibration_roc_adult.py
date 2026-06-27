import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc
from xgboost import XGBClassifier


ADULT_DATA_FILE = "adult.data"
ADULT_TEST_FILE = "adult.test"

OUTPUT_DIR = "graphs_adult"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]

DROP_ALWAYS = ["fnlwgt", "education"]


def load_adult_no_sensitive():
    """
    Loads Adult Income data and builds the no-sensitive feature set.
    Removes direct sensitive attributes: age and sex.
    Keeps proxy variables such as marital_status, relationship, occupation, native_country.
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
    df["race_group"] = (
        df["race"].str.strip().str.lower().str.replace("-", "_").str.replace(" ", "_")
    )

    y = df["income_binary"]

    sensitive_df = df[["gender", "age_group", "intersection_group", "race_group"]].copy()

    drop_cols = [
        "income",
        "income_binary",
        "gender",
        "age_group",
        "intersection_group",
        "race_group",
        "age",
        "sex",
    ] + DROP_ALWAYS

    X = df.drop(columns=drop_cols, errors="ignore")
    X = pd.get_dummies(X, drop_first=True)

    return X, y, sensitive_df


def make_xgb_model():
    """
    Uses a stable XGBoost configuration for probability-based ROC and calibration analysis.
    """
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


def plot_calibration_by_group(y_true, y_prob, group_values, group_name, output_path):
    plt.figure(figsize=(8, 6))

    # Colourblind-friendly colours: blue, orange, purple/pink, sky blue, black.
    colors = ["#0072B2", "#E69F00", "#CC79A7", "#56B4E9", "#000000"]
    markers = ["o", "s", "^", "D", "x"]

    for idx, group in enumerate(sorted(group_values.unique())):
        mask = group_values == group

        if mask.sum() < 20:
            continue

        prob_true, prob_pred = calibration_curve(
            y_true[mask],
            y_prob[mask],
            n_bins=8,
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
    plt.title(f"Adult Income: Calibration Curve by {group_name}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def plot_roc_by_group(y_true, y_prob, group_values, group_name, output_path):
    plt.figure(figsize=(8, 6))

    # Colourblind-friendly colours: blue, orange, purple/pink, sky blue, black.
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
    plt.title(f"Adult Income: ROC Curve by {group_name}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, y, sensitive_df = load_adult_no_sensitive()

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
        "race_group": "Race Group",
    }

    for col, label in group_columns.items():
        plot_calibration_by_group(
            y_true=y_test,
            y_prob=y_prob,
            group_values=sens_test[col],
            group_name=label,
            output_path=f"{OUTPUT_DIR}/adult_xgb_no_sensitive_calibration_{col}.png",
        )

        plot_roc_by_group(
            y_true=y_test,
            y_prob=y_prob,
            group_values=sens_test[col],
            group_name=label,
            output_path=f"{OUTPUT_DIR}/adult_xgb_no_sensitive_roc_{col}.png",
        )


if __name__ == "__main__":
    main()