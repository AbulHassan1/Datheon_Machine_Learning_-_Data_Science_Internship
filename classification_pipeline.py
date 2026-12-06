"""
Multi-Class Benchmark Classification Pipeline (Iris)
----------------------------------------------------
End-to-end pipeline:
  1. Load data with Pandas
  2. Exploratory pairplot (Seaborn)
  3. 80/20 stratified train/test split
  4. Feature scaling with StandardScaler (fit on train only -> no data leakage)
  5. Train Logistic Regression and Decision Tree
  6. Benchmark accuracy, precision, recall, F1
  7. Confusion matrix heatmaps and decision boundary plots

Usage:
    python classification_pipeline.py [path/to/iris.csv]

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TARGET = "species"


def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        sys.exit(f"Error: dataset '{path}' not found.")
    print(f"Loaded {path}: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print("Class distribution:\n", df[TARGET].value_counts().to_string(), "\n")
    return df


def plot_pairplot(df: pd.DataFrame) -> None:
    grid = sns.pairplot(df, hue=TARGET, palette="Set2", corner=True)
    grid.figure.suptitle("Iris Pairplot (Exploratory Analysis)", y=1.02)
    grid.savefig(os.path.join(OUTPUT_DIR, "pairplot.png"), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_confusion_matrices(models: dict, X_test, y_test, labels) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5))
    for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test), labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def plot_decision_boundaries(X, y, labels, feature_names) -> None:
    """
    Decision boundaries need 2 features, so we train 2D versions of both
    models on the two petal features (the most discriminative ones).
    """
    X2 = X[feature_names].values
    X2_train, X2_test, y_train, y_test = train_test_split(
        X2, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(X2_train)
    X2_train, X2_test = scaler.transform(X2_train), scaler.transform(X2_test)

    label_to_int = {lab: i for i, lab in enumerate(labels)}
    y_train_i = np.array([label_to_int[v] for v in y_train])
    y_test_i = np.array([label_to_int[v] for v in y_test])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
    }
    x_min, x_max = X2_train[:, 0].min() - 1, X2_train[:, 0].max() + 1
    y_min, y_max = X2_train[:, 1].min() - 1, X2_train[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cmap_bg = matplotlib.colors.ListedColormap(["#cfe8dc", "#fde3cf", "#d6dcf0"])
    cmap_pts = ["#2ca02c", "#ff7f0e", "#1f4fd8"]
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X2_train, y_train_i)
        zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, zz, cmap=cmap_bg, alpha=0.9)
        for i, lab in enumerate(labels):
            mask = y_test_i == i
            ax.scatter(X2_test[mask, 0], X2_test[mask, 1], c=cmap_pts[i],
                       edgecolor="k", s=60, label=lab)
        acc = accuracy_score(y_test_i, model.predict(X2_test))
        ax.set_title(f"{name} Decision Boundary\n(test points shown, accuracy={acc:.2f})")
        ax.set_xlabel(f"{feature_names[0]} (scaled)")
        ax.set_ylabel(f"{feature_names[1]} (scaled)")
        ax.legend(title="Species")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "decision_boundaries.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "iris.csv")

    # 1. Load
    df = load_data(data_path)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    labels = sorted(y.unique())

    # 2. EDA
    plot_pairplot(df)

    # 3. Split 80/20 (stratified keeps class balance in both sets)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")

    # 4. Scale (fit on training data only to avoid data leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 5. Train
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0)
        results.append({"Model": name, "Accuracy": acc, "Precision (macro)": prec,
                        "Recall (macro)": rec, "F1-score (macro)": f1})

        print("=" * 60)
        print(f"{name}")
        print("=" * 60)
        print(classification_report(y_test, preds, zero_division=0))

    # 6. Benchmark table
    results_df = pd.DataFrame(results).round(4)
    print("BENCHMARK SUMMARY")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    # 7. Plots
    plot_confusion_matrices(models, X_test_s, y_test, labels)
    plot_decision_boundaries(X, y, labels, ["petal_length", "petal_width"])
    print(f"\nPlots and metrics saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
