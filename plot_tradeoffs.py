import os
import pandas as pd
import matplotlib.pyplot as plt


DATASETS = [
    {
        "name": "German Credit",
        "results_file": "results/final_cv_results_all_models.csv",
        "output_dir": "graphs",
        "output_file": "german_accuracy_vs_gender_dp_scatter.png",
    },
    {
        "name": "Adult Income",
        "results_file": "results_adult/final_cv_results_all_models.csv",
        "output_dir": "graphs_adult",
        "output_file": "adult_accuracy_vs_gender_dp_scatter.png",
    },
]


def clean_metric(value):
    """
    Converts values like '0.855 ± 0.005' into 0.855.
    Also handles already-numeric values.
    """
    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    value = str(value)

    if "±" in value:
        value = value.split("±")[0].strip()

    try:
        return float(value)
    except ValueError:
        return None


def shorten_model_name(name):
    """
    Keeps labels readable on the scatter plot.
    """
    name = str(name)

    replacements = {
        "Logistic Regression": "LR",
        "Decision Tree": "DT",
        "Random Forest": "RF",
        "Stacking Ensemble": "Stacking",
        "proxy-reduced": "proxy",
        "no-sensitive": "no-sens",
        "ThresholdOptimizer": "ThreshOpt",
        "Demographic Parity": "DP",
        "Intersection": "Inter.",
        "LightGBM": "LGBM",
        "XGBoost": "XGB",
    }

    for old, new in replacements.items():
        name = name.replace(old, new)

    return name


def read_results_csv(results_file):
    """
    Reads the standard results CSV produced by save_results_to_csv in metrics.py.
    Columns are normalised to lowercase before parsing to guard against case drift.
    """
    df = pd.read_csv(results_file)
    df.columns = df.columns.str.strip().str.lower()

    if "model" not in df.columns:
        raise ValueError(
            f"Could not find 'model' column in {results_file}. "
            f"Columns found: {list(df.columns)}"
        )

    converted = pd.DataFrame()
    converted["Model"] = df["model"]
    converted["Accuracy_value"] = df["accuracy_mean"].apply(clean_metric)
    converted["F1_value"] = df["f1_mean"].apply(clean_metric)
    converted["Gender_DP_value"] = df["gender_dp_diff_mean"].apply(clean_metric)
    return converted


def make_tradeoff_plot(dataset):
    results_file = dataset["results_file"]
    output_dir = dataset["output_dir"]
    output_file = dataset["output_file"]
    dataset_name = dataset["name"]

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(results_file):
        print(f"Skipping {dataset_name}: missing {results_file}")
        return

    plot_df = read_results_csv(results_file)

    plot_df = plot_df.dropna(subset=["Accuracy_value", "Gender_DP_value"])

    plt.figure(figsize=(13, 8))
    plt.scatter(plot_df["Accuracy_value"], plot_df["Gender_DP_value"], s=55)

    for _, row in plot_df.iterrows():
        plt.annotate(
            shorten_model_name(row["Model"]),
            (row["Accuracy_value"], row["Gender_DP_value"]),
            fontsize=7,
            alpha=0.8,
            xytext=(4, 4),
            textcoords="offset points",
        )

    plt.xlabel("Accuracy")
    plt.ylabel("Gender Demographic Parity Difference")
    plt.title(f"{dataset_name}: Accuracy vs Gender Fairness Trade-off")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(output_dir, output_file)
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def main():
    for dataset in DATASETS:
        make_tradeoff_plot(dataset)


if __name__ == "__main__":
    main()