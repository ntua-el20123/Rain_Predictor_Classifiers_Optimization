"""
Hyperparameter Optimization

Performs grid search with 5-fold cross-validation on seven classifiers,
evaluates the optimized models on the validation set, and generates a
second Kaggle submission file.
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    # ── Load preprocessed data ───────────────────────────────────────
    data     = joblib.load(OUTPUT_DIR / "preprocessed.pkl")
    X_train  = data["X_train"]
    X_val    = data["X_val"]
    y_train  = data["y_train"]
    y_val    = data["y_val"]
    X_test   = data["X_test"]
    test_ids = data["test_ids"]

    print(f"Training: {X_train.shape}   Validation: {X_val.shape}\n")

    # ── Classifiers & parameter grids ────────────────────────────────
    classifiers = {
        "NB":  GaussianNB(),
        "KNN": KNeighborsClassifier(),
        "LR":  LogisticRegression(random_state=7),
        "MLP": MLPClassifier(random_state=7),
        "SVC": SVC(random_state=7),
        "DT":  DecisionTreeClassifier(random_state=7),
        "RF":  RandomForestClassifier(random_state=7),
    }

    param_grids = {
        "NB":  {},
        "KNN": {"n_neighbors": [3, 5, 7, 9]},
        "LR":  {"C": [0.1, 1, 10], "max_iter": [5000]},
        "MLP": {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "alpha": [0.0001, 0.001],
            "max_iter": [1000],
        },
        "SVC": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
        "DT":  {"max_depth": [None, 10, 20], "min_samples_split": [2, 5, 10]},
        "RF":  {"n_estimators": [100, 200], "max_depth": [None, 10, 20]},
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=7)

    # ── Grid search ──────────────────────────────────────────────────
    best_estimators = {}
    best_params     = {}
    scores          = {}

    print("Hyperparameter Optimization (5-fold CV)")
    print("-" * 55)
    for name, clf in classifiers.items():
        gs = GridSearchCV(
            clf, param_grids[name],
            cv=cv, scoring="f1_weighted", n_jobs=-1,
        )
        gs.fit(X_train, y_train)

        best_estimators[name] = gs.best_estimator_
        best_params[name]     = gs.best_params_
        f1 = f1_score(y_val, gs.best_estimator_.predict(X_val), average="weighted")
        scores[name] = f1
        print(f"  {name:4s}  F1 = {f1:.4f}  {gs.best_params_}")

    best_name = max(scores, key=scores.get)
    print(f"\nBest model: {best_name} (F1 = {scores[best_name]:.4f})\n")

    # ── Bar chart ────────────────────────────────────────────────────
    names  = list(scores.keys())
    values = list(scores.values())
    colors = ["#2ecc71" if n == best_name else "#3498db" for n in names]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, values, color=colors)
    for bar, v in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    plt.xlabel("Classifier")
    plt.ylabel("Weighted F1 Score")
    plt.title("Model Comparison — Optimized Parameters")
    margin = (max(values) - min(values)) * 0.15
    plt.ylim(max(0, min(values) - margin), min(1, max(values) + margin))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "optimized_comparison.png", dpi=150)
    plt.close()

    # ── Kaggle submission ────────────────────────────────────────────
    best_clf    = best_estimators[best_name]
    predictions = best_clf.predict(X_test)
    submission  = pd.DataFrame({"ID": test_ids, "RainTomorrow": predictions})
    submission.to_csv("submission_optimized.csv", index=False)

    # ── Report ───────────────────────────────────────────────────────
    with open(OUTPUT_DIR / "optimization_report.txt", "w") as f:
        f.write("OPTIMIZATION REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Optimized Performance\n" + "-" * 60 + "\n")
        for name, v in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            tag = "  << best" if name == best_name else ""
            f.write(f"  {name:4s}  F1 = {v:.4f}{tag}\n")

        f.write("\nBest Hyperparameters\n" + "-" * 60 + "\n")
        for name in names:
            f.write(f"  {name}: {best_params[name]}\n")

        f.write(f"\nSubmission: submission_optimized.csv ({len(submission)} rows)\n")
        f.write(f"Model used: {best_name}\n")

    print("Saved: output/optimized_comparison.png")
    print("Saved: output/optimization_report.txt")
    print(f"Saved: submission_optimized.csv ({len(submission)} predictions)")


if __name__ == "__main__":
    main()
