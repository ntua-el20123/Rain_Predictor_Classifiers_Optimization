"""
Model Training & Evaluation

Trains seven classifiers with default parameters on the preprocessed
data, evaluates them using weighted F1 score, and generates a Kaggle
submission file with the best-performing model.
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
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

    # ── Define classifiers (default parameters) ─────────────────────
    classifiers = {
        "NB":  GaussianNB(),
        "KNN": KNeighborsClassifier(),
        "LR":  LogisticRegression(max_iter=4000, random_state=7),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=7),
        "SVC": SVC(random_state=7),
        "DT":  DecisionTreeClassifier(random_state=7),
        "RF":  RandomForestClassifier(random_state=7),
    }

    # ── Train & evaluate ─────────────────────────────────────────────
    scores = {}
    print("Training & Evaluation (default parameters)")
    print("-" * 50)
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        f1 = f1_score(y_val, clf.predict(X_val), average="weighted")
        scores[name] = f1
        print(f"  {name:4s}  F1 = {f1:.4f}")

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
    plt.title("Model Comparison — Default Parameters")
    margin = (max(values) - min(values)) * 0.15
    plt.ylim(max(0, min(values) - margin), min(1, max(values) + margin))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # ── Kaggle submission ────────────────────────────────────────────
    best_clf    = classifiers[best_name]
    predictions = best_clf.predict(X_test)
    submission  = pd.DataFrame({"ID": test_ids, "RainTomorrow": predictions})
    submission.to_csv("submission.csv", index=False)

    # ── Report ───────────────────────────────────────────────────────
    with open(OUTPUT_DIR / "training_report.txt", "w") as f:
        f.write("TRAINING & EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write("Classifiers (default parameters)\n")
        f.write("-" * 60 + "\n")
        for name, v in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            tag = "  << best" if name == best_name else ""
            f.write(f"  {name:4s}  F1 = {v:.4f}{tag}\n")
        f.write(f"\nSubmission: submission.csv ({len(submission)} rows)\n")
        f.write(f"Model used: {best_name}\n")

    print("Saved: output/model_comparison.png")
    print("Saved: output/training_report.txt")
    print(f"Saved: submission.csv ({len(submission)} predictions)")


if __name__ == "__main__":
    main()

