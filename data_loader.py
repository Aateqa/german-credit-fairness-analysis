"""
Data loading and preprocessing for the German Credit dataset.

Constructs three feature sets:
  - Original          : all 20 features, one-hot encoded
  - No-sensitive      : age and personal_status_sex removed
  - Proxy-reduced     : sensitive attributes plus correlated proxy columns removed

Protected attributes derived:
  - gender            : mapped from personal_status_sex (A91/A93/A94 = male, A92/A95 = female)
  - age_group         : under_30 or 30_plus
  - intersection_group: gender + age_group combined
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from config import DATA_FILE

COLUMNS = [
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

# Proxy columns are correlated with age/gender and are removed in the
# proxy-reduced feature set to prevent indirect discrimination
PROXY_COLUMNS = [
    "employment_since",
    "housing",
    "property",
    "telephone",
    "foreign_worker",
]

# Mapping from personal_status_sex codes to binary gender labels
GENDER_MAP = {
    "A91": "male",    # male divorced/separated
    "A92": "female",  # female divorced/separated/married
    "A93": "male",    # male single
    "A94": "male",    # male married/widowed
    "A95": "female",  # female single
}

def load_data():
    """
    Loads the German Credit dataset and returns encoded feature matrices,
    the target vector, and a fairness metadata frame.

    Returns
    -------
    df                      : raw DataFrame with derived columns appended
    X_original_encoded      : all features, one-hot encoded
    X_no_sensitive_encoded  : age and sex removed before encoding
    X_proxy_reduced_encoded : sensitive and proxy columns removed before encoding
    y                       : binary approval target (1 = good credit, 0 = bad)
    fairness_data           : DataFrame with gender, age_group, intersection_group
    """
    df = pd.read_csv(DATA_FILE, sep=r"\s+", header=None, names=COLUMNS)

    print("\nDATASET SUMMARY")
    print("=" * 80)
    print("Shape:", df.shape)
    print("Risk counts:")
    print(df["risk"].value_counts())

    # Risk 1 = good credit (approved), risk 2 = bad credit (denied)
    df["approved"] = df["risk"].map({1: 1, 2: 0})

    df["gender"] = df["personal_status_sex"].map(GENDER_MAP)
    df["age_group"] = df["age"].apply(lambda x: "under_30" if x < 30 else "30_plus")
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

    fairness_data = df[["gender", "age_group", "intersection_group"]].copy()
    y = df["approved"]

    # Feature set 1: all original features
    X_original = df.drop(columns=[
        "risk", "approved", "gender", "age_group", "intersection_group",
    ])
    X_original_encoded = pd.get_dummies(X_original, drop_first=True)

    # Feature set 2: sensitive attributes (age, sex) removed
    X_no_sensitive = df.drop(columns=[
        "risk", "approved", "gender", "age_group", "intersection_group",
        "personal_status_sex", "age",
    ])
    X_no_sensitive_encoded = pd.get_dummies(X_no_sensitive, drop_first=True)

    # Feature set 3: sensitive attributes and proxy columns removed
    X_proxy_reduced = df.drop(columns=[
        "risk", "approved", "gender", "age_group", "intersection_group",
        "personal_status_sex", "age",
    ] + PROXY_COLUMNS)
    X_proxy_reduced_encoded = pd.get_dummies(X_proxy_reduced, drop_first=True)

    print("\nFEATURE SET SHAPES")
    print("=" * 80)
    print("Original:", X_original_encoded.shape)
    print("No-sensitive:", X_no_sensitive_encoded.shape)
    print("Proxy-reduced:", X_proxy_reduced_encoded.shape)

    return (
        df,
        X_original_encoded,
        X_no_sensitive_encoded,
        X_proxy_reduced_encoded,
        y,
        fairness_data,
    )
