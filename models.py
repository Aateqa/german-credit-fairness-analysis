"""
Model factory functions for the bias detection pipeline.

Each make_* function returns a fresh, unfitted model instance so that the same
configuration can be reused independently across cross-validation folds.
"""

import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from config import RANDOM_STATE, N_SPLITS

def make_xgb():
    """Standard XGBoost configuration used across all baseline feature sets."""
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
    """
    XGBoost with parameters tuned via RandomizedSearchCV on the proxy-reduced
    feature set. Adds stronger regularisation (gamma, reg_alpha, reg_lambda)
    to reduce overfitting on the smaller feature space.
    """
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

def make_lgbm():
    """Standard LightGBM configuration used within the stacking ensemble."""
    return LGBMClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_samples=10,
        random_state=RANDOM_STATE,
        verbose=-1,
    )

def make_lgbm_tuned():
    """
    LightGBM with an expanded tree depth and more leaves, trained at a lower
    learning rate with bagging to improve stability on the proxy-reduced feature set.
    """
    return LGBMClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.03,
        num_leaves=40,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=0.5,
        min_child_samples=8,
        bagging_freq=1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )

def make_catboost():
    """
    CatBoost gradient boosting. Handles categorical features natively via
    ordered target statistics, which avoids the need for one-hot encoding
    and can capture feature interactions that XGBoost and LightGBM miss.
    """
    return CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3,
        random_seed=RANDOM_STATE,
        verbose=0,
    )

def make_catboost_tuned():
    """
    CatBoost with stronger regularisation and more iterations, tuned for the
    proxy-reduced feature set. Higher l2_leaf_reg and subsample reduce variance
    on smaller feature spaces where individual trees risk memorising training data.
    """
    return CatBoostClassifier(
        iterations=500,
        depth=7,
        learning_rate=0.03,
        l2_leaf_reg=5,
        subsample=0.8,
        colsample_bylevel=0.8,
        random_seed=RANDOM_STATE,
        verbose=0,
    )

def make_stacking(rf_class_weight=None):
    """
    Stacking ensemble combining Logistic Regression, Random Forest, XGBoost,
    LightGBM, and CatBoost as level-0 learners with a Logistic Regression
    meta-learner. Probabilities are cross-fitted to avoid label leakage.
    rf_class_weight is forwarded to the Random Forest base learner.
    """
    base_estimators = [
        ("lr", LogisticRegression(max_iter=10000, solver="liblinear", C=0.5)),
        ("rf", RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=5,
            class_weight=rf_class_weight,
            random_state=RANDOM_STATE,
        )),
        ("xgb", make_xgb()),
        ("lgbm", make_lgbm()),
        ("cat", make_catboost()),
    ]
    return StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=10000, solver="liblinear", C=1.0),
        cv=5,
        passthrough=False,
        n_jobs=-1,
    )

def get_models(rf_class_weight=None):
    """
    Returns the full dictionary of models evaluated in each cross-validation run.
    A new instance is created on every call so folds do not share state.

    rf_class_weight: optional dict passed to RandomForestClassifier's class_weight
      parameter. Pass {1: 1, 0: 2} for German Credit (70/30 imbalance) to prevent
      the forest from defaulting to majority-class predictions. Leave None for Adult
      Income where the 75/25 split does not produce the same degenerate behaviour.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=10000, solver="liblinear"),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=5,
            class_weight=rf_class_weight,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": make_xgb(),
        "LightGBM": make_lgbm(),
        "CatBoost": make_catboost(),
        "Stacking Ensemble": make_stacking(rf_class_weight=rf_class_weight),
    }

def run_optional_xgb_tuning(X_proxy_reduced_encoded, y):
    """
    Runs RandomizedSearchCV over a broad XGBoost hyperparameter grid.
    Results are printed to stdout but not automatically applied to the pipeline.
    Enable via RUN_TUNING = True in config.py.
    """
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
