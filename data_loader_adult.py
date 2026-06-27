"""
Data loading and preprocessing for the UCI Adult Income dataset.

Combines the train split (adult.data, 32,561 rows) and test split
(adult.test, 16,281 rows) into a single 48,842-row dataset so that
all cross-validation folds are drawn from the full available sample.

Constructs three feature sets mirroring the German Credit pipeline:
  Original         : all features after dropping fnlwgt and education
  No-sensitive     : sex and age removed
  Proxy-reduced    : sensitive features plus correlated proxy columns removed

Protected attributes:
  sex              : Male / Female (directly available)
  age_group        : under_30 / 30_plus (same threshold as German Credit)
  intersection_group: sex + age_group combined

Proxy columns removed in the proxy-reduced set are features that encode
social roles strongly correlated with sex or race:
  relationship     : contains husband/wife categories that encode sex
  marital-status   : correlates with sex and age
  occupation       : labour-market segregation makes this a sex/race proxy
  native-country   : 41 sparse categories that serve as a race proxy
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np


ADULT_DATA_FILE = "adult.data"
ADULT_TEST_FILE = "adult.test"

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

# fnlwgt is a census sampling weight, not a real applicant feature
# education is a string duplicate of education_num; keep the numeric version
DROP_ALWAYS = ["fnlwgt", "education"]

# Proxy columns correlated with sex or race in the Adult dataset
PROXY_COLUMNS = [
    "relationship",
    "marital_status",
    "occupation",
    "native_country",
]


def _load_raw():
    """
    Loads and concatenates adult.data and adult.test into a single DataFrame.
    The test file has a comment header line and trailing periods on labels
    which are stripped before concatenation.
    """
    train = pd.read_csv(
        ADULT_DATA_FILE,
        header=None,
        names=COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values="?",
    )

    test = pd.read_csv(
        ADULT_TEST_FILE,
        header=None,
        names=COLUMNS,
        sep=r",\s*",
        engine="python",
        na_values="?",
        skiprows=1,
    )

    # Test split appends a period to each label, e.g. "<=50K." — strip it
    test["income"] = test["income"].str.rstrip(".")

    df = pd.concat([train, test], ignore_index=True)
    return df


def load_adult_data():
    """
    Loads the Adult Income dataset and returns encoded feature matrices,
    the target vector, and a fairness metadata frame.

    Rows with missing values (~2,000 rows in workclass, occupation,
    native_country) are dropped. This leaves 45,222 rows.

    Returns
    -------
    df                      : cleaned DataFrame with derived columns appended
    X_original_encoded      : all retained features, one-hot encoded
    X_no_sensitive_encoded  : sex and age removed before encoding
    X_proxy_reduced_encoded : sensitive and proxy columns removed before encoding
    y                       : binary income target (1 = >50K, 0 = <=50K)
    fairness_data           : DataFrame with gender, age_group, intersection_group, race_group
    """
    df = _load_raw()

    # Drop rows with missing values
    df = df.dropna().reset_index(drop=True)

    # Binary target
    df["income_binary"] = (df["income"].str.strip() == ">50K").astype(int)

    # Protected attributes
    # Renamed to 'gender' so all downstream metric and CV functions work unchanged
    df["gender"] = df["sex"].str.strip().str.lower()
    df["age_group"] = df["age"].apply(lambda x: "under_30" if x < 30 else "30_plus")
    df["intersection_group"] = df["gender"] + "_" + df["age_group"]
    # Normalise race to lowercase_underscore format for consistent key naming
    df["race_group"] = (
        df["race"].str.strip().str.lower().str.replace("-", "_").str.replace(" ", "_")
    )

    print("\nADULT INCOME DATASET SUMMARY")
    print("=" * 80)
    print("Shape after dropping missing rows:", df.shape)
    print("\nIncome distribution:")
    print(df["income_binary"].value_counts())
    print("\nGender counts:")
    print(df["gender"].value_counts())
    print("\nAge group counts:")
    print(df["age_group"].value_counts())
    print("\nIntersection group counts:")
    print(df["intersection_group"].value_counts())
    print("\nRace group counts:")
    print(df["race_group"].value_counts())

    fairness_data = df[["gender", "age_group", "intersection_group", "race_group"]].copy()
    y = df["income_binary"]

    metadata_drop = [
        "income",
        "income_binary",
        "gender",
        "age_group",
        "intersection_group",
        "race_group",
    ] + DROP_ALWAYS

    # Feature set 1: original retained features.
    # Keeps direct sensitive attributes such as age and sex.
    X_original = df.drop(columns=metadata_drop, errors="ignore")
    X_original_encoded = pd.get_dummies(X_original, drop_first=True)

    # Feature set 2: removes only direct sensitive attributes.
    # Keeps proxy variables such as marital_status, relationship, occupation, and native_country.
    X_no_sensitive = df.drop(columns=metadata_drop + ["age", "sex"], errors="ignore")
    X_no_sensitive_encoded = pd.get_dummies(X_no_sensitive, drop_first=True)

    # Feature set 3: removes direct sensitive attributes and selected proxy variables.
    X_proxy_reduced = df.drop(
        columns=metadata_drop + ["age", "sex"] + PROXY_COLUMNS,
        errors="ignore",
    )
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
