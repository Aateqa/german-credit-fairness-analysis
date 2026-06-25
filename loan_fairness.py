import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from xgboost import XGBClassifier

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
    false_negative_rate,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)

from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer

# CONFIG

RANDOM_STATE = 42
N_SPLITS = 5
DATA_FILE = "german.data"

RUN_TUNING = False

RUN_SHAP = True

RUN_SINGLE_SPLIT_DETAIL = False
 
# LOAD DATASET
columns = [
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
    "risk",
]

df = pd.read_csv(DATA_FILE, sep=r"\s+", header=None, names=columns)

print("\nDATASET SUMMARY")
print("=" * 80)
print("Shape:", df.shape)
print("Risk counts:")
print(df["risk"].value_counts())
 
# TARGET AND PROTECTED ATTRIBUTES
 
# Converts the original risk label into the approval label used for modelling.
df["approved"] = df["risk"].map({1: 1, 2: 0})

# Extracts gender from the dataset's coded personal-status column.
df["gender"] = df["personal_status_sex"].map({
    "A91": "male",
    "A92": "female",
    "A93": "male",
    "A94": "male",
    "A95": "female",
})

# Splits age into two protected groups for fairness evaluation.
df["age_group"] = df["age"].apply(lambda x: "under_30" if x < 30 else "30_plus")

# Combines gender and age so subgroup fairness can also be checked.
df["intersection_group"] = df["gender"] + "_" + df["age_group"]

print("\nTARGET AND PROTECTED ATTRIBUTE COUNTS")
print("=" * 80)
print("Approved counts:")
print(df["approved"].value_counts())
print("\nGender counts:")
print(df["gender"].value_counts())
print("\nAge group counts:")
print(df["age_group"].value_counts())
print("\nIntersection group counts:")
print(df["intersection_group"].value_counts())

# FEATURE SETS

# Stores protected-group labels separately from the model features.
fairness_data = df[["gender", "age_group", "intersection_group"]].copy()
y = df["approved"]

X_original = df.drop(columns=[
    "risk",
    "approved",
    "gender",
    "age_group",
    "intersection_group",
])
X_original_encoded = pd.get_dummies(X_original, drop_first=True)

# Removes direct age and sex information from the feature set.
X_no_sensitive = df.drop(columns=[
    "risk",
    "approved",
    "gender",
    "age_group",
    "intersection_group",
    "personal_status_sex",
    "age",
])
X_no_sensitive_encoded = pd.get_dummies(X_no_sensitive, drop_first=True)

# Lists variables that may indirectly reflect protected or socioeconomic status.
proxy_columns = [
    "employment_since",
    "housing",
    "property",
    "telephone",
    "foreign_worker",
]

X_proxy_reduced = df.drop(columns=[
    "risk",
    "approved",
    "gender",
    "age_group",
    "intersection_group",
    "personal_status_sex",
    "age",
] + proxy_columns)
X_proxy_reduced_encoded = pd.get_dummies(X_proxy_reduced, drop_first=True)

print("\nFEATURE SET SHAPES")
print("=" * 80)
print("Original:", X_original_encoded.shape)
print("No-sensitive:", X_no_sensitive_encoded.shape)
print("Proxy-reduced:", X_proxy_reduced_encoded.shape)

# MODEL FACTORIES

# Creates the XGBoost model used for the main baseline experiments.
def make_xgb():
    return XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )

def make_xgb_tuned_proxy():
    # Builds the tuned XGBoost model using the best search parameters.
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        gamma=0.2,
        reg_alpha=0.01,
        reg_lambda=1.5,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )

# Returns fresh model objects so each fold starts with an untrained model.
def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),
        "XGBoost": make_xgb(),
    }
 
# TUNING BLOCK

# Searches for better XGBoost settings on the proxy-reduced feature set.
def run_optional_xgb_tuning():
    print("\n\nOPTIONAL HYPERPARAMETER TUNING: XGBOOST PROXY-REDUCED")
    print("=" * 80)

    xgb_tuning_model = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")

    xgb_param_grid = {
        "n_estimators": [100, 150, 200, 250, 300, 400],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 5],
        "gamma": [0, 0.05, 0.1, 0.2, 0.3],
        "reg_alpha": [0, 0.01, 0.05, 0.1],
        "reg_lambda": [0.5, 1, 1.5, 2, 3],
    }

    tuning_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    random_search = RandomizedSearchCV(
        estimator=xgb_tuning_model,
        param_distributions=xgb_param_grid,
        n_iter=40,
        scoring="accuracy",
        cv=tuning_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    random_search.fit(X_proxy_reduced_encoded, y)

    print("\nBest XGBoost proxy-reduced parameters:")
    print(random_search.best_params_)
    print("\nBest XGBoost proxy-reduced CV accuracy:")
    print(round(random_search.best_score_, 4))

    return random_search


if RUN_TUNING:
    run_optional_xgb_tuning()

# METRIC HELPERS

# Calculates precision without failing if a model predicts no positives.
def safe_precision(y_true, y_pred):
    return precision_score(y_true, y_pred, zero_division=0)

def safe_recall(y_true, y_pred):
    return recall_score(y_true, y_pred, zero_division=0)

def safe_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0)

# Formats cross-validation results as mean plus/minus standard deviation.
def mean_std(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"

def group_metric_gap(y_true, y_pred, sensitive_features, metric_func):
    # Calculates the gap between the highest and lowest group score.
    metric_frame = MetricFrame(
        metrics=metric_func,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )
    values = metric_frame.by_group.astype(float)
    return values.max() - values.min()

# Creates empty lists for every metric that will be collected across folds.
def empty_metric_store(model_names):
    results = {}
    # Sets up a separate metric list for each model name.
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

# Adds one fold's predictive and fairness scores to the results dictionary.
def append_metric_dict(results, model_name, y_true, y_pred, fair_test):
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

    # Repeats the fairness calculation for gender, age, and intersectional groups.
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


# Prints the basic predictive performance scores for one fitted model.
def print_model_results(name, y_true, y_pred):
    print(f"\n{name} Results")
    print("-" * 60)
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
    print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 3))
    print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 3))
    print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 3))
    print("Error rate:", round(1 - accuracy_score(y_true, y_pred), 3))


# Prints TP, FP, TN, and FN counts for each protected group.
def print_confusion_by_group(model_name, y_true, y_pred, fair_data):
    print(f"\nCONFUSION MATRIX BREAKDOWN: {model_name}")
    print("=" * 80)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    print(f"Overall: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

    temp = fair_data.copy()
    temp["actual"] = np.asarray(y_true)
    temp["predicted"] = np.asarray(y_pred)

    # Shows the confusion-matrix counts separately for each protected grouping.
    for group_col in ["gender", "age_group", "intersection_group"]:
        print(f"\nBy {group_col}:")
        # Goes through each group value, such as male, female, under_30, or 30_plus.
        for group in temp[group_col].unique():
            group_df = temp[temp[group_col] == group]
            tn, fp, fn, tp = confusion_matrix(
                group_df["actual"],
                group_df["predicted"],
                labels=[0, 1],
            ).ravel()
            print(f"  {group}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")

# Prints the collected results as markdown tables for the report.
def print_report_tables(results, title):
    print(f"\n\n{title}")
    print("=" * 120)

    print("\nTABLE 1: Predictive Performance")
    print("=" * 120)
    print("| Model | Accuracy | Precision | Recall | F1-score | Error Rate |")
    print("|---|---:|---:|---:|---:|---:|")
    # Adds one row per model for the predictive performance table.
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
    # Adds one row per model for approval-rate fairness.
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
    # Adds one row per model for TPR, FPR, and Equalized Odds gaps.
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
    # Adds one row per model for false-rejection gaps.
    for model_name, metrics in results.items():
        print(
            f"| {model_name} | "
            f"{mean_std(metrics['gender_fnr_gap'])} | "
            f"{mean_std(metrics['age_fnr_gap'])} | "
            f"{mean_std(metrics['intersection_fnr_gap'])} |"
        )


# Saves the full set of mean and standard-deviation results to a CSV file.
def save_results_to_csv(results, filename):
    rows = []
    # Converts each model's collected scores into one CSV row.
    for model_name, metrics in results.items():
        row = {"model": model_name}
        # Saves both raw mean/std columns and a formatted report-ready column.
        for metric_name, values in metrics.items():
            row[f"{metric_name}_mean"] = np.mean(values)
            row[f"{metric_name}_std"] = np.std(values)
            row[f"{metric_name}_formatted"] = mean_std(values)
        rows.append(row)
    pd.DataFrame(rows).to_csv(filename, index=False)
    print(f"\nSaved CSV: {filename}")

# SINGLE-SPLIT 

# Runs an optional 80/20 split for detailed checks outside the main CV results.
def run_single_split_detail():
    print("\n\nSINGLE 80/20 SPLIT DETAIL")
    print("=" * 80)

    # Runs the same check for each version of the feature set.
    for label, X_data in [
        ("Original Features", X_original_encoded),
        ("Without Sensitive Attributes", X_no_sensitive_encoded),
        ("Proxy-Reduced Features", X_proxy_reduced_encoded),
    ]:
        print(f"\n\nSINGLE SPLIT: {label}")
        print("=" * 80)
        X_train, X_test, y_train, y_test, fair_train, fair_test = train_test_split(
            X_data,
            y,
            fairness_data,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Fits each baseline model on the current train/test split.
        for name, model in get_models().items():
            if name == "Logistic Regression":
                model.fit(X_train_scaled, y_train)
                pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                pred = model.predict(X_test)

            report_name = f"{name} - {label}"
            print_model_results(report_name, y_test, pred)
            print_confusion_by_group(report_name, y_test, pred, fair_test)


if RUN_SINGLE_SPLIT_DETAIL:
    run_single_split_detail()

# 5-FOLD CV: STANDARD MODELS

# Runs 5-fold cross-validation for the standard models on one feature set.
def cross_validate_standard_models(X_data, y_data, fair_data, label):
    print(f"\n\n5-FOLD CROSS-VALIDATION: {label}")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    model_names = list(get_models().keys())
    results = empty_metric_store(model_names)

    # Each fold trains on one part of the data and tests on the held-out part.
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for {label}...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        scaler_cv = StandardScaler()
        X_train_scaled_cv = scaler_cv.fit_transform(X_train_cv)
        X_test_scaled_cv = scaler_cv.transform(X_test_cv)

        # Trains all baseline models inside the current fold.
        for model_name, model in get_models().items():
            if model_name == "Logistic Regression":
                model.fit(X_train_scaled_cv, y_train_cv)
                y_pred_cv = model.predict(X_test_scaled_cv)
            else:
                model.fit(X_train_cv, y_train_cv)
                y_pred_cv = model.predict(X_test_cv)

            append_metric_dict(results, model_name, y_test_cv, y_pred_cv, fair_test_cv)

    print_report_tables(results, f"CV REPORT TABLES: {label}")
    return results

cv_results_original = cross_validate_standard_models(
    X_original_encoded,
    y,
    fairness_data,
    "Original Features",
)

cv_results_no_sensitive = cross_validate_standard_models(
    X_no_sensitive_encoded,
    y,
    fairness_data,
    "Without Sensitive Attributes",
)

cv_results_proxy_reduced = cross_validate_standard_models(
    X_proxy_reduced_encoded,
    y,
    fairness_data,
    "Without Sensitive Attributes + Proxy-Reduced Features",
)

combined_standard_cv_results = {}
# Labels the original-feature results as baseline models.
for model_name, metrics in cv_results_original.items():
    combined_standard_cv_results[f"{model_name} baseline"] = metrics
# Labels the sensitive-attribute removal results.
for model_name, metrics in cv_results_no_sensitive.items():
    combined_standard_cv_results[f"{model_name} no-sensitive"] = metrics
# Labels the proxy-reduced results.
for model_name, metrics in cv_results_proxy_reduced.items():
    combined_standard_cv_results[f"{model_name} proxy-reduced"] = metrics

print_report_tables(
    combined_standard_cv_results,
    "FINAL MAIN CROSS-VALIDATED TABLES: BASELINE VS NO-SENSITIVE VS PROXY-REDUCED MODELS",
)

#5-FOLD CV: TUNED XGBOOST PROXY-REDUCED

# Tests the tuned proxy-reduced XGBoost model across five folds.
def cross_validate_tuned_xgb_proxy(X_data, y_data, fair_data):
    print("\n\n5-FOLD CROSS-VALIDATION: TUNED XGBOOST PROXY-REDUCED")
    print("=" * 80)

    model_names = ["Tuned XGBoost proxy-reduced"]
    results = empty_metric_store(model_names)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    # Repeats the tuned model test across the same five-fold setup.
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Tuned XGBoost proxy-reduced...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        model = make_xgb_tuned_proxy()
        model.fit(X_train_cv, y_train_cv)
        y_pred_cv = model.predict(X_test_cv)

        append_metric_dict(results, "Tuned XGBoost proxy-reduced", y_test_cv, y_pred_cv, fair_test_cv)

    print_report_tables(results, "CV REPORT TABLES: TUNED XGBOOST PROXY-REDUCED")
    return results

cv_results_tuned_xgb_proxy = cross_validate_tuned_xgb_proxy(
    X_proxy_reduced_encoded,
    y,
    fairness_data,
)

# 5-FOLD CV: IN-PROCESSING MITIGATION

# Trains fairness-constrained Logistic Regression models with Fairlearn.
def cross_validate_fairlearn_lr(X_data, y_data, fair_data):
    print("\n\n5-FOLD CROSS-VALIDATION: IN-PROCESSING MITIGATION")
    print("=" * 80)

    model_names = [
        "Fairlearn LR - Gender Demographic Parity",
        "Fairlearn LR - Age Demographic Parity",
        "Fairlearn LR - Intersection Demographic Parity",
    ]
    results = empty_metric_store(model_names)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    configs = [
        ("Fairlearn LR - Gender Demographic Parity", "gender"),
        ("Fairlearn LR - Age Demographic Parity", "age_group"),
        ("Fairlearn LR - Intersection Demographic Parity", "intersection_group"),
    ]

    # Tests the fairness-constrained models on each fold.
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for Fairlearn LR...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_train_cv = fair_data.iloc[train_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        scaler_cv = StandardScaler()
        X_train_scaled_cv = scaler_cv.fit_transform(X_train_cv)
        X_test_scaled_cv = scaler_cv.transform(X_test_cv)

        # Trains one constrained model for each protected-group setting.
        for model_name, sensitive_col in configs:
            fair_model = ExponentiatedGradient(
                estimator=LogisticRegression(max_iter=1000),
                constraints=DemographicParity(),
            )
            fair_model.fit(
                X_train_scaled_cv,
                y_train_cv,
                sensitive_features=fair_train_cv[sensitive_col],
            )
            y_pred_cv = fair_model.predict(X_test_scaled_cv)
            append_metric_dict(results, model_name, y_test_cv, y_pred_cv, fair_test_cv)

    print_report_tables(results, "CV REPORT TABLES: IN-PROCESSING MITIGATION")
    return results

cv_results_inprocessing = cross_validate_fairlearn_lr(
    X_original_encoded,
    y,
    fairness_data,
)
 
# 5-FOLD CV: POST-PROCESSING MITIGATION

# Applies threshold-based post-processing to the no-sensitive XGBoost model.
def cross_validate_threshold_optimizer(X_data, y_data, fair_data):
    print("\n\n5-FOLD CROSS-VALIDATION: POST-PROCESSING MITIGATION")
    print("=" * 80)

    model_names = [
        "XGBoost no-sensitive + ThresholdOptimizer Gender DP",
        "XGBoost no-sensitive + ThresholdOptimizer Age DP",
        "XGBoost no-sensitive + ThresholdOptimizer Intersection DP",
        "XGBoost no-sensitive + ThresholdOptimizer Intersection EO",
    ]
    results = empty_metric_store(model_names)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    configs = [
        ("XGBoost no-sensitive + ThresholdOptimizer Gender DP", "gender", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Age DP", "age_group", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Intersection DP", "intersection_group", "demographic_parity"),
        ("XGBoost no-sensitive + ThresholdOptimizer Intersection EO", "intersection_group", "equalized_odds"),
    ]

    # Applies the threshold method separately in each fold.
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_data, y_data), start=1):
        print(f"Running fold {fold}/{N_SPLITS} for ThresholdOptimizer...")

        X_train_cv = X_data.iloc[train_idx]
        X_test_cv = X_data.iloc[test_idx]
        y_train_cv = y_data.iloc[train_idx]
        y_test_cv = y_data.iloc[test_idx]
        fair_train_cv = fair_data.iloc[train_idx]
        fair_test_cv = fair_data.iloc[test_idx]

        # Tries a different threshold constraint for each fairness target.
        for model_name, sensitive_col, constraint in configs:
            threshold_model = ThresholdOptimizer(
                estimator=make_xgb(),
                constraints=constraint,
                objective="balanced_accuracy_score",
                predict_method="predict_proba",
                prefit=False,
            )
            threshold_model.fit(
                X_train_cv,
                y_train_cv,
                sensitive_features=fair_train_cv[sensitive_col],
            )
            y_pred_cv = threshold_model.predict(
                X_test_cv,
                sensitive_features=fair_test_cv[sensitive_col],
            )
            append_metric_dict(results, model_name, y_test_cv, y_pred_cv, fair_test_cv)

    print_report_tables(results, "CV REPORT TABLES: POST-PROCESSING MITIGATION")
    return results


cv_results_postprocessing = cross_validate_threshold_optimizer(
    X_no_sensitive_encoded,
    y,
    fairness_data,
)

# FINAL COMBINED SUMMARY TABLES

final_results = {}
final_results.update(combined_standard_cv_results)
final_results.update(cv_results_tuned_xgb_proxy)
final_results.update(cv_results_inprocessing)
final_results.update(cv_results_postprocessing)

print_report_tables(
    final_results,
    "FINAL FULL CROSS-VALIDATED RESULTS: ALL MODELS AND MITIGATION STRATEGIES",
)

save_results_to_csv(final_results, "final_cv_results_all_models.csv")

# SHORT INTERPRETATION NOTES

print("\n\nINTERPRETATION NOTES")
print("=" * 80)
print("""
1. Main results are reported with 5-fold cross-validation as mean ± standard deviation.
2. Predictive metrics include accuracy, precision, recall, F1-score, and error rate.
3. Demographic parity metrics include DP Difference and Disparate Impact Ratio.
4. Error-rate parity metrics include TPR gap, FPR gap, FNR gap, and Equalized Odds Difference.
5. TPR gap is also Equal Opportunity Difference because positive class = approved.
6. FNR gap captures false rejection disparity: good applicants wrongly denied.
7. FPR gap captures bad-risk applicants wrongly approved.
8. The final full table compares baseline, no-sensitive, proxy-reduced, tuned XGBoost,
   in-processing, and post-processing methods.
9. The tuned XGBoost proxy-reduced parameters came from RandomizedSearchCV and are included
   as a separate model, so its fairness can be compared against the untuned proxy-reduced model.
""")

# SHAP EXPLAINABILITY

# Creates SHAP plots and feature-importance tables for one XGBoost model.
def run_xgb_shap_analysis(model_name, X_data, y_data, output_prefix, tuned=False):
    print(f"\nRunning SHAP analysis for: {model_name}")
    print("-" * 80)

    X_train_shap, X_test_shap, y_train_shap, y_test_shap = train_test_split(
        X_data,
        y_data,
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

    shap.summary_plot(shap_values, X_test_shap, plot_type="bar", show=False)
    plt.title(f"SHAP Feature Importance - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_values, X_test_shap, show=False)
    plt.title(f"SHAP Summary Plot - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": X_test_shap.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False)

    shap_importance.to_csv(f"{output_prefix}_shap_importance.csv", index=False)

    print(f"\nTop 15 SHAP features for {model_name}:")
    print(shap_importance.head(15))
    print("\nSaved files:")
    print(f"- {output_prefix}_shap_bar.png")
    print(f"- {output_prefix}_shap_summary.png")
    print(f"- {output_prefix}_shap_importance.csv")

    return shap_importance

# Compares SHAP feature effects across gender, age, and intersectional groups.
def run_groupwise_shap_analysis(
    model_name,
    X_data,
    y_data,
    fair_data,
    output_prefix,
    tuned=False,
    top_n=10,
):
    print(f"\nRunning group-wise SHAP analysis for: {model_name}")
    print("-" * 80)

    X_train_shap, X_test_shap, y_train_shap, y_test_shap, fair_train_shap, fair_test_shap = train_test_split(
        X_data,
        y_data,
        fair_data,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_data,
    )

    shap_model = make_xgb_tuned_proxy() if tuned else make_xgb()
    shap_model.fit(X_train_shap, y_train_shap)

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_test_shap)

    shap_df = pd.DataFrame(shap_values, columns=X_test_shap.columns, index=X_test_shap.index)
    abs_shap_df = shap_df.abs()

    global_importance = pd.DataFrame({
        "feature": X_test_shap.columns,
        "mean_abs_shap": abs_shap_df.mean(axis=0).values,
    }).sort_values(by="mean_abs_shap", ascending=False)

    top_features = global_importance.head(top_n)["feature"].tolist()

    print(f"\nTop {top_n} features used for group-wise SHAP comparison:")
    # Prints the features that will be compared across groups.
    for i, feature in enumerate(top_features, start=1):
        print(f"{i}. {feature}")

    all_group_results = []

    # Runs the group-wise SHAP comparison for each protected grouping.
    for protected_attr in ["gender", "age_group", "intersection_group"]:
        rows = []

        # Selects each group value within the current protected attribute.
        for group_value in sorted(fair_test_shap[protected_attr].unique()):
            group_mask = fair_test_shap[protected_attr] == group_value

            # Records the average SHAP effect for each selected feature.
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
        csv_name = f"{output_prefix}_groupwise_shap_{protected_attr}.csv"
        group_result.to_csv(csv_name, index=False)
        all_group_results.append(group_result)

        print(f"\nSaved group-wise SHAP CSV for {protected_attr}: {csv_name}")
        print(group_result.pivot(index="feature", columns="group", values="mean_shap").round(4))

    combined_group_results = pd.concat(all_group_results, ignore_index=True)
    combined_csv_name = f"{output_prefix}_groupwise_shap_all.csv"
    combined_group_results.to_csv(combined_csv_name, index=False)

    print(f"\nSaved combined group-wise SHAP CSV: {combined_csv_name}")
    return combined_group_results


if RUN_SHAP:
    # Runs the SHAP explainability experiments.
    print("\n\nSHAP EXPLAINABILITY ANALYSIS")
    print("=" * 80)

    xgb_baseline_shap_importance = run_xgb_shap_analysis(
        model_name="XGBoost Baseline",
        X_data=X_original_encoded,
        y_data=y,
        output_prefix="xgb_baseline",
    )

    xgb_no_sensitive_shap_importance = run_xgb_shap_analysis(
        model_name="XGBoost Without Sensitive Attributes",
        X_data=X_no_sensitive_encoded,
        y_data=y,
        output_prefix="xgb_no_sensitive",
    )

    xgb_proxy_reduced_shap_importance = run_xgb_shap_analysis(
        model_name="XGBoost Proxy-Reduced",
        X_data=X_proxy_reduced_encoded,
        y_data=y,
        output_prefix="xgb_proxy_reduced",
    )

    xgb_proxy_reduced_groupwise_shap = run_groupwise_shap_analysis(
        model_name="XGBoost Proxy-Reduced",
        X_data=X_proxy_reduced_encoded,
        y_data=y,
        fair_data=fairness_data,
        output_prefix="xgb_proxy_reduced",
        tuned=False,
        top_n=10,
    )

    tuned_xgb_proxy_shap_importance = run_xgb_shap_analysis(
        model_name="Tuned XGBoost Proxy-Reduced",
        X_data=X_proxy_reduced_encoded,
        y_data=y,
        output_prefix="tuned_xgb_proxy_reduced",
        tuned=True,
    )

    print("\n\nSHAP FEATURE COMPARISON")
    print("=" * 80)
    print("\nTop 15 features: XGBoost Baseline")
    print(xgb_baseline_shap_importance.head(15))
    print("\nTop 15 features: XGBoost Without Sensitive Attributes")
    print(xgb_no_sensitive_shap_importance.head(15))
    print("\nTop 15 features: XGBoost Proxy-Reduced")
    print(xgb_proxy_reduced_shap_importance.head(15))
    print("\nTop 15 features: Tuned XGBoost Proxy-Reduced")
    print(tuned_xgb_proxy_shap_importance.head(15))
