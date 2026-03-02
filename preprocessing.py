"""
Data Preprocessing

Applies feature engineering, missing-value imputation, categorical
encoding, and numerical scaling.  Splits the training data 70/30,
preprocesses the Kaggle test set with the same fitted transformers,
and persists all artifacts to output/preprocessed.pkl.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ── helpers ──────────────────────────────────────────────────────────

def engineer_features(df):
    """Create composite features and drop redundant columns."""
    df = df.copy()
    df["Month"] = pd.to_datetime(df["Date"]).dt.month

    df["TempAvg"]       = (df["Temp9am"]      + df["Temp3pm"])      / 2
    df["TempDiff"]      =  df["Temp3pm"]      - df["Temp9am"]
    df["PressureAvg"]   = (df["Pressure9am"]  + df["Pressure3pm"])  / 2
    df["PressureDiff"]  =  df["Pressure9am"]  - df["Pressure3pm"]
    df["HumidityDiff"]  =  df["Humidity9am"]  - df["Humidity3pm"]
    df["WindSpeedAvg"]  = (df["WindSpeed9am"] + df["WindSpeed3pm"]) / 2
    df["WindSpeedDiff"] =  df["WindSpeed3pm"] - df["WindSpeed9am"]
    df["CloudAvg"]      = (df["Cloud9am"]     + df["Cloud3pm"])     / 2

    drop_cols = [
        "Date", "MinTemp", "MaxTemp", "Evaporation",
        "WindDir9am", "WindDir3pm",
        "Temp9am", "Temp3pm", "Pressure9am", "Pressure3pm",
        "Humidity9am", "Humidity3pm", "WindSpeed9am", "WindSpeed3pm",
        "Cloud9am", "Cloud3pm",
    ]
    df.drop(columns=drop_cols, inplace=True)
    return df


def impute_missing(df):
    """Median-fill key columns, then forward-fill the rest.""
    df = df.copy()
    for col in ["Sunshine"]:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    df = df.ffill()
    return df


# ── main pipeline ────────────────────────────────────────────────────

def main():
    # Load data
    train_df = pd.read_csv("train-val.csv")
    test_df  = pd.read_csv("test.csv")

    # Feature engineering
    train_df = engineer_features(train_df)
    test_df  = engineer_features(test_df)

    # Imputation
    train_df = impute_missing(train_df)
    test_df  = impute_missing(test_df)

    print("Missing values after imputation:")
    print(f"  train: {train_df.isnull().sum().sum()}")
    print(f"  test:  {test_df.isnull().sum().sum()}\n")

    # Separate features / target
    X = train_df.drop("RainTomorrow", axis=1)
    y = train_df["RainTomorrow"]

    # Align test columns to training order
    test_ids = test_df["ID"].astype(int)
    X_test_raw = test_df[X.columns]

    # ── Categorical encoding ────────────────────────────────────────
    cat_cols = ["WindGustDir", "Location"]
    pass_cols_enc = [c for c in X.columns if c not in cat_cols]
    col_order_enc = cat_cols + pass_cols_enc

    encoding_transformer = ColumnTransformer(
        transformers=[
            ("ordinal", OrdinalEncoder(), ["WindGustDir"]),
            ("target",  TargetEncoder(),  ["Location"]),
        ],
        remainder="passthrough",
    )

    X_enc = pd.DataFrame(
        encoding_transformer.fit_transform(X, y), columns=col_order_enc
    )
    X_test_enc = pd.DataFrame(
        encoding_transformer.transform(X_test_raw), columns=col_order_enc
    )

    # ── Numerical scaling ───────────────────────────────────────────
    num_features = [
        c for c in train_df.select_dtypes(include=np.number).columns
        if c not in ("ID", "RainTomorrow")
    ]
    pass_cols_sc = [c for c in X_enc.columns if c not in num_features]
    col_order_sc = num_features + pass_cols_sc

    scaling_transformer = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), num_features)],
        remainder="passthrough",
    )

    X_scaled = pd.DataFrame(
        scaling_transformer.fit_transform(X_enc), columns=col_order_sc
    )
    X_test_scaled = pd.DataFrame(
        scaling_transformer.transform(X_test_enc), columns=col_order_sc
    )

    # Restore column order and fix ID dtype
    feature_order = [c for c in train_df.columns if c != "RainTomorrow"]
    X_scaled      = X_scaled[feature_order]
    X_test_scaled = X_test_scaled[feature_order]
    X_scaled["ID"]      = X_scaled["ID"].astype(int)
    X_test_scaled["ID"] = X_test_scaled["ID"].astype(int)

    # Drop any remaining NaN rows before splitting
    valid = X_scaled.notna().all(axis=1)
    X_scaled = X_scaled[valid].reset_index(drop=True)
    y = y[valid].reset_index(drop=True)

    # ── Train / validation split (70 / 30) ──────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.3, random_state=7
    )

    # Feature columns for model input (exclude ID)
    feature_cols = [c for c in X_train.columns if c != "ID"]
    X_train_feat = X_train[feature_cols].reset_index(drop=True)
    X_val_feat   = X_val[feature_cols].reset_index(drop=True)
    X_test_feat  = X_test_scaled[feature_cols].reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_val   = y_val.reset_index(drop=True)

    print(f"Training set:   {X_train_feat.shape}")
    print(f"Validation set: {X_val_feat.shape}")
    print(f"Test set:       {X_test_feat.shape}")
    print(f"Features:       {len(feature_cols)}\n")

    # ── Persist artifacts ────────────────────────────────────────────
    artifacts = {
        "X_train":      X_train_feat,
        "X_val":        X_val_feat,
        "y_train":      y_train,
        "y_val":        y_val,
        "X_test":       X_test_feat,
        "test_ids":     test_ids,
        "feature_cols": feature_cols,
    }
    artifact_path = OUTPUT_DIR / "preprocessed.pkl"
    joblib.dump(artifacts, artifact_path)

    # ── Report ───────────────────────────────────────────────────────
    with open(OUTPUT_DIR / "preprocessing_report.txt", "w") as f:
        f.write("PREPROCESSING REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("Feature Engineering\n" + "-" * 60 + "\n")
        f.write("Composite features: TempAvg, TempDiff, PressureAvg,\n")
        f.write("  PressureDiff, HumidityDiff, WindSpeedAvg,\n")
        f.write("  WindSpeedDiff, CloudAvg, Month\n\n")

        f.write("Dropped Columns\n" + "-" * 60 + "\n")
        f.write("Date, MinTemp, MaxTemp, Evaporation, WindDir9am,\n")
        f.write("WindDir3pm, Temp9am, Temp3pm, Pressure9am, Pressure3pm,\n")
        f.write("Humidity9am, Humidity3pm, WindSpeed9am, WindSpeed3pm,\n")
        f.write("Cloud9am, Cloud3pm\n\n")

        f.write("Missing-Value Handling\n" + "-" * 60 + "\n")
        f.write("Sunshine: median imputation\n")
        f.write("Remaining: forward fill\n\n")

        f.write("Encoding\n" + "-" * 60 + "\n")
        f.write("WindGustDir: Ordinal Encoding\n")
        f.write("Location:    Target Encoding\n\n")

        f.write("Scaling\n" + "-" * 60 + "\n")
        f.write("StandardScaler applied to all numerical features\n\n")

        f.write("Dataset Sizes\n" + "-" * 60 + "\n")
        f.write(f"Training:   {X_train_feat.shape}\n")
        f.write(f"Validation: {X_val_feat.shape}\n")
        f.write(f"Test:       {X_test_feat.shape}\n")

    print(f"Saved: {artifact_path}")
    print("Saved: output/preprocessing_report.txt")


if __name__ == "__main__":
    main()
