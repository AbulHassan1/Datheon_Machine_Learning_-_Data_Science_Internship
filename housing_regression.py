"""
Real Estate Housing Price Prediction: OLS vs Ridge (L2) vs Lasso (L1)
---------------------------------------------------------------------
Pipeline:
  1. Load California Housing data (housing.csv)
  2. Feature engineering (ratio + interaction features)
  3. Correlation heatmap and VIF (multicollinearity check)
  4. Preprocessing: median imputation + StandardScaler (numeric),
     one-hot encoding (ocean_proximity) -- all inside a Pipeline so that
     nothing is learned from the test set
  5. Fit OLS, and Ridge / Lasso tuned with GridSearchCV over alpha
  6. Compare RMSE, MAE, R2 on the held-out test set
  7. Plots: predicted vs actual, residual distributions, coefficients

Usage:
    python housing_regression.py [path/to/housing.csv]

Outputs are saved in the 'outputs/' folder next to this script.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "median_house_value"
Y_SCALE = 100_000  # models are fit on the target in $100k units (keeps the
                   # Lasso/Ridge penalty well-scaled); metrics are reported in $
CATEGORICAL = ["ocean_proximity"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


# --------------------------- data & features ---------------------------- #
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        sys.exit(f"Error: dataset '{path}' not found.")
    print(f"Loaded {path}: {df.shape[0]} rows, {df.shape[1]} columns")
    missing = df.isna().sum()
    print("Missing values:\n", missing[missing > 0].to_string(), "\n")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Row-wise engineered features (no statistics learned from the data, so
    computing them before the split causes no leakage).
    """
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    # Interaction features
    df["income_x_age"] = df["median_income"] * df["housing_median_age"]
    df["income_x_rooms_per_hh"] = df["median_income"] * df["rooms_per_household"]
    df["lat_x_long"] = df["latitude"] * df["longitude"]
    return df


def build_preprocessor(numeric_cols: list) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


# ------------------------- multicollinearity ---------------------------- #
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    corr = df.drop(columns=CATEGORICAL).corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation Heatmap (engineered features included)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R2_j), regressing feature j on all other features."""
    X = X.copy()
    X = X.fillna(X.median())
    vifs = []
    for col in X.columns:
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        vifs.append({"feature": col, "VIF": 1 / (1 - r2) if r2 < 1 else np.inf})
    return pd.DataFrame(vifs).sort_values("VIF", ascending=False).reset_index(drop=True)


# ------------------------------- modeling ------------------------------- #
def evaluate(name: str, model, X_test, y_test) -> dict:
    preds = model.predict(X_test) * Y_SCALE  # back to dollars
    return {
        "Model": name,
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "MAE": mean_absolute_error(y_test, preds),
        "R2": r2_score(y_test, preds),
    }, preds


def plot_pred_vs_actual(preds: dict, y_test) -> None:
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5), sharex=True, sharey=True)
    lims = [y_test.min(), y_test.max()]
    for ax, (name, p) in zip(axes, preds.items()):
        ax.scatter(y_test, p, s=6, alpha=0.3, color="#1f77b4")
        ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
        ax.set_title(name)
        ax.set_xlabel("Actual median house value ($)")
        ax.legend()
    axes[0].set_ylabel("Predicted median house value ($)")
    fig.suptitle("Predicted vs Actual (test set)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "predicted_vs_actual.png"), dpi=150)
    plt.close(fig)


def plot_residuals(preds: dict, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, p in preds.items():
        sns.kdeplot(y_test - p, ax=axes[0], label=name, fill=True, alpha=0.15)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_title("Residual Distribution (actual - predicted)")
    axes[0].set_xlabel("Residual ($)")
    axes[0].legend()

    best_name = list(preds)[-1]  # last = Lasso; show its residuals vs fitted
    p = preds[best_name]
    axes[1].scatter(p, y_test - p, s=6, alpha=0.3, color="#ff7f0e")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_title(f"Residuals vs Fitted ({best_name})")
    axes[1].set_xlabel("Predicted value ($)")
    axes[1].set_ylabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "residual_analysis.png"), dpi=150)
    plt.close(fig)


def plot_coefficients(coefs: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    coefs.plot.barh(ax=ax, width=0.8)
    ax.set_title("Model Coefficients (standardized features)")
    ax.set_xlabel("$ change in predicted value per 1 std-dev of feature")
    ax.axvline(0, color="k", lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "coefficients.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "housing.csv")

    # 1-2. Load + engineer
    df = engineer_features(load_data(data_path))
    numeric_cols = [c for c in df.columns if c not in CATEGORICAL + [TARGET]]

    # 3. Multicollinearity diagnostics
    plot_correlation_heatmap(df)
    vif = compute_vif(df[numeric_cols])
    vif.round(2).to_csv(os.path.join(OUTPUT_DIR, "vif.csv"), index=False)
    print("Variance Inflation Factors (VIF > 10 = strong multicollinearity):")
    print(vif.round(2).head(8).to_string(index=False), "\n")

    # 4. Split
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    # 5. Models
    preprocessor = build_preprocessor(numeric_cols)
    ols = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
    ridge = GridSearchCV(
        Pipeline([("prep", preprocessor), ("model", Ridge())]),
        {"model__alpha": np.logspace(-4, 3, 15)},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    lasso = GridSearchCV(
        Pipeline([("prep", preprocessor), ("model", Lasso(max_iter=100000, tol=1e-3))]),
        {"model__alpha": np.logspace(-5, 0, 11)},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)

    models = {"OLS": ols, "Ridge (L2)": ridge, "Lasso (L1)": lasso}
    results, preds = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train / Y_SCALE)
        metrics, p = evaluate(name, model, X_test, y_test)
        results.append(metrics)
        preds[name] = p
        if hasattr(model, "best_params_"):
            print(f"{name}: best alpha = {model.best_params_['model__alpha']:.4g} "
                  f"(CV RMSE = ${-model.best_score_ * Y_SCALE:,.0f})")

    # 6. Benchmark table
    results_df = pd.DataFrame(results)
    results_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    print("\nBENCHMARK SUMMARY (test set)")
    print(results_df.round(3).to_string(index=False))

    # Coefficients: shows how L1/L2 handle correlated features
    feature_names = (numeric_cols +
                     list(ols.named_steps["prep"].named_transformers_["cat"]
                          .get_feature_names_out(CATEGORICAL)))
    # coefficients in $ change in median value per 1 std-dev change in the feature
    coefs = pd.DataFrame({
        "OLS": ols.named_steps["model"].coef_,
        "Ridge": ridge.best_estimator_.named_steps["model"].coef_,
        "Lasso": lasso.best_estimator_.named_steps["model"].coef_,
    }, index=feature_names) * Y_SCALE
    coefs.round(2).to_csv(os.path.join(OUTPUT_DIR, "coefficients.csv"))
    zeroed = coefs.index[coefs["Lasso"].abs() < 1e-9].tolist()
    print(f"\nLasso set {len(zeroed)} of {len(coefs)} coefficients to exactly zero: {zeroed}")

    # 7. Plots
    plot_pred_vs_actual(preds, y_test)
    plot_residuals(preds, y_test)
    plot_coefficients(coefs)
    print(f"\nPlots and metrics saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
