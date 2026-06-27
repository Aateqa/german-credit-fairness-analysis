"""
Global configuration constants for the bias detection pipeline.
"""

# Seed for all random operations to ensure reproducible results
RANDOM_STATE = 42

# Number of stratified folds used throughout cross-validation
N_SPLITS = 5

# Path to the raw German Credit dataset file
DATA_FILE = "german.data"

# Set to True to run RandomizedSearchCV for XGBoost hyperparameters before the main run
RUN_TUNING = False

# Set to True to run SHAP explainability analysis after cross-validation
RUN_SHAP = True

# Set to True to print per-fold confusion matrices on a single 80/20 split
RUN_SINGLE_SPLIT_DETAIL = False

# Set to True to run counterfactual fairness analysis after cross-validation
RUN_COUNTERFACTUAL = True

# Set to True to run calibration and ROC curve analysis after cross-validation
RUN_CALIBRATION = True
