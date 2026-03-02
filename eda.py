"""
Exploratory Data Analysis

Examines the rain-prediction dataset: shape, types, class balance,
correlations, and feature distributions. Saves visualisations and a
summary report to output/.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    df = pd.read_csv("train-val.csv")
    n_samples, n_features = df.shape

    # ── Dataset overview ─────────────────────────────────────────────
    print(f"Samples: {n_samples}   Features: {n_features}\n")

    print("Data types:")
    print(df.dtypes, "\n")

    print("Columns:", df.columns.tolist(), "\n")

    # ── Target distribution ──────────────────────────────────────────
    target_counts = df["RainTomorrow"].value_counts()
    print(f"Target classes: {len(target_counts)}")
    for label, count in target_counts.items():
        print(f"  {label}: {count} ({count / n_samples * 100:.1f}%)")
    print()

    # ── Missing values ───────────────────────────────────────────────
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print("Missing values:")
        for col, count in missing.items():
            print(f"  {col}: {count} ({count / n_samples * 100:.1f}%)")
        print()

    # ── Descriptive statistics ───────────────────────────────────────
    print("Descriptive statistics:")
    print(df.describe().round(2), "\n")

    # ── Correlation heatmap ──────────────────────────────────────────
    numerical = df.select_dtypes(include="number")
    corr = numerical.corr().round(2)

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=150)
    plt.close()

    # ── Feature distributions ────────────────────────────────────────
    df.hist(figsize=(14, 12))
    plt.suptitle("Feature Distributions", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)
    plt.close()

    # ── Save report ──────────────────────────────────────────────────
    with open(OUTPUT_DIR / "eda_report.txt", "w") as f:
        f.write("EXPLORATORY DATA ANALYSIS REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Samples: {n_samples}\nFeatures: {n_features}\n\n")

        f.write("Data Types\n" + "-" * 60 + "\n")
        f.write(df.dtypes.to_string() + "\n\n")

        f.write("Target Distribution\n" + "-" * 60 + "\n")
        for label, count in target_counts.items():
            f.write(f"  {label}: {count} ({count / n_samples * 100:.1f}%)\n")
        f.write("\n")

        if not missing.empty:
            f.write("Missing Values\n" + "-" * 60 + "\n")
            for col, count in missing.items():
                f.write(f"  {col}: {count} ({count / n_samples * 100:.1f}%)\n")
            f.write("\n")

        f.write("Descriptive Statistics\n" + "-" * 60 + "\n")
        f.write(df.describe().round(2).to_string() + "\n")

    print("Saved: output/correlation_matrix.png")
    print("Saved: output/feature_distributions.png")
    print("Saved: output/eda_report.txt")


if __name__ == "__main__":
    main()
