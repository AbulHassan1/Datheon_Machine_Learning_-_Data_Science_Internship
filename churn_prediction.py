"""
Predictive Customer Churn Classifier (Random Forest & XGBoost)
--------------------------------------------------------------
Pipeline:
  1. Load Telco Customer Churn data, clean TotalCharges (text -> numeric)
  2. Stratified 80/20 train/test split
  3. One-hot encode categoricals inside a Pipeline (no leakage)
  4. Handle class imbalance two ways and compare them:
       a) class weighting  (RandomForest class_weight, XGBoost scale_pos_weight)
       b) SMOTE oversampling (applied to training folds only)
  5. 5-fold stratified cross-validation (ROC-AUC) + held-out test evaluation
  6. ROC curves for all models, top-10 feature importances

Usage:
    python churn_prediction.py [path/to/Telco-Customer-Churn.csv]

Requires: pandas scikit-learn xgboost imbalanced-learn matplotlib seaborn
Outputs are saved in the 'outputs/' folder next to this script.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TARGET = "Churn"


# ------------------------------ data prep -------------------------------- #
def load_and_clean(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        sys.exit(f"Error: dataset '{path}' not found.")
    print(f"Loaded {path}: {df.shape[0]} rows, {df.shape[1]} columns")

    df = df.drop(columns=["customerID"])  # identifier, not a feature

    # TotalCharges is stored as text; blank strings become NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_null = int(df["TotalCharges"].isna().sum())
    if n_null:
        only_new = (df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all()
        print(f"TotalCharges nulls: {n_null} (all have tenure == 0: {only_new})")
        # Brand-new customers haven't been billed yet -> 0 is the correct value
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    rate = df[TARGET].mean()
    print(f"Churn rate: {rate:.1%} (imbalance ratio "
          f"{(1 - rate) / rate:.2f}:1 non-churn to churn)\n")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


# ------------------------------- models ---------------------------------- #
def build_models(X: pd.DataFrame, y: pd.Series) -> dict:
    """Four pipelines: {RF, XGBoost} x {class weighting, SMOTE}."""
    neg, pos = (y == 0).sum(), (y == 1).sum()

    def rf(**kw):
        return RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            random_state=RANDOM_STATE, n_jobs=-1, **kw)

    def xgb(**kw):
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1, **kw)

    def pipe(model, smote=False):
        steps = [("prep", build_preprocessor(X))]
        if smote:
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        steps.append(("model", model))
        return ImbPipeline(steps)

    return {
        "Random Forest (class weight)": pipe(rf(class_weight="balanced")),
        "XGBoost (scale_pos_weight)": pipe(xgb(scale_pos_weight=neg / pos)),
        "Random Forest (SMOTE)": pipe(rf(), smote=True),
        "XGBoost (SMOTE)": pipe(xgb(), smote=True),
    }


# ------------------------------- plotting -------------------------------- #
def plot_roc(curves: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.500)")
    ax.axhline(0, color="none")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves: Customer Churn Prediction (test set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150)
    plt.close(fig)


def top_features(fitted, n: int = 10) -> pd.Series:
    names = fitted.named_steps["prep"].get_feature_names_out()
    names = [x.split("__", 1)[1] for x in names]
    imp = pd.Series(fitted.named_steps["model"].feature_importances_, index=names)
    return imp.sort_values(ascending=False).head(n)


def plot_importances(fitted_models: dict) -> pd.DataFrame:
    chosen = {
        "Random Forest": fitted_models["Random Forest (class weight)"],
        "XGBoost": fitted_models["XGBoost (scale_pos_weight)"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    table = {}
    for ax, (name, fitted) in zip(axes, chosen.items()):
        imp = top_features(fitted)
        table[name] = imp
        imp.iloc[::-1].plot.barh(ax=ax, color="#1f77b4")
        ax.set_title(f"Top 10 Feature Importances: {name}")
        ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "feature_importances.png"), dpi=150)
    plt.close(fig)
    return pd.concat(table, axis=1)


# --------------------------------- main ---------------------------------- #
def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_path = (sys.argv[1] if len(sys.argv) > 1
                 else os.path.join(BASE_DIR, "Telco-Customer-Churn.csv"))

    df = load_and_clean(data_path)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(X, y)

    rows, curves, fitted_models = [], {}, {}
    for name, model in models.items():
        # Cross-validation on training data (SMOTE only touches training folds)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

        model.fit(X_train, y_train)
        fitted_models[name] = model
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, proba)
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[name] = (fpr, tpr, auc)
        rows.append({
            "Model": name,
            "CV ROC-AUC": cv_scores.mean(),
            "CV Std": cv_scores.std(),
            "Test ROC-AUC": auc,
            "PR-AUC": average_precision_score(y_test, proba),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        })
        print(f"{name:<30} CV AUC {cv_scores.mean():.4f} +/- {cv_scores.std():.4f} | "
              f"Test AUC {auc:.4f}")

    results = pd.DataFrame(rows).round(4)
    results.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    print("\nBENCHMARK SUMMARY (test set, threshold = 0.5)")
    print(results.to_string(index=False))

    best = results.loc[results["Test ROC-AUC"].idxmax()]
    status = "MEETS" if best["Test ROC-AUC"] > 0.80 else "BELOW"
    print(f"\nBest model: {best['Model']} (ROC-AUC {best['Test ROC-AUC']:.4f}) "
          f"-> {status} the 0.80 target")

    plot_roc(curves)
    importances = plot_importances(fitted_models)
    importances.round(4).to_csv(os.path.join(OUTPUT_DIR, "top10_feature_importances.csv"))
    print("\nTop 10 features:\n", importances.round(4).to_string())
    print(f"\nPlots and metrics saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
