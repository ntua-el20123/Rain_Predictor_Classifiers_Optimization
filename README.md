# Rain Predictor — Classifier Comparison & Optimization

A binary classification study on Australian weather data: can we predict
whether it will rain tomorrow? Seven classifiers are trained, evaluated,
and then optimized through grid search with cross-validation to find the
best-performing model.

---

## 1. Objective

Given 24 meteorological features recorded at weather stations across
Australia, predict the binary target **RainTomorrow** (0 = no rain,
1 = rain). The evaluation metric is the **weighted F1 score**.

## 2. Dataset

| File | Samples | Features | Description |
|------|---------|----------|-------------|
| `train-val.csv` | 7 262 | 24 | Training & validation set |
| `test.csv` | 2 421 | 23 | Kaggle test set (no target) |

The target is **imbalanced**: 77.4% of samples are class 0 (no rain) and
22.6% are class 1 (rain). Several features have significant missing-value
rates — most notably Evaporation (41.8%), Sunshine (47.4%), Cloud9am
(36.8%), and Cloud3pm (38.8%).

## 3. Pipeline

The project is split into four standalone scripts, each corresponding to
a distinct stage. They must be run **in order**; steps 3 and 4 both depend
on the artifacts produced by step 2.

| Step | Script | Task |
|------|--------|------|
| 1 | `eda.py` | Exploratory data analysis |
| 2 | `preprocessing.py` | Feature engineering, imputation, encoding, scaling, split |
| 3 | `train_evaluate.py` | Train & evaluate classifiers with default parameters |
| 4 | `optimize.py` | Hyperparameter optimization via GridSearchCV (5-fold CV) |

### Quick Start

```bash
pip install -r requirements.txt

python eda.py
python preprocessing.py
python train_evaluate.py
python optimize.py
```

All outputs (plots, reports, submission CSVs) are written to `output/`.

## 4. Preprocessing

**Feature engineering** — Nine composite features were created from
paired morning/afternoon measurements to reduce dimensionality while
preserving signal:

| Feature | Formula |
|---------|---------|
| TempAvg | (Temp9am + Temp3pm) / 2 |
| TempDiff | Temp3pm − Temp9am |
| PressureAvg | (Pressure9am + Pressure3pm) / 2 |
| PressureDiff | Pressure9am − Pressure3pm |
| HumidityDiff | Humidity9am − Humidity3pm |
| WindSpeedAvg | (WindSpeed9am + WindSpeed3pm) / 2 |
| WindSpeedDiff | WindSpeed3pm − WindSpeed9am |
| CloudAvg | (Cloud9am + Cloud3pm) / 2 |
| Month | Extracted from Date |

After engineering, 16 redundant or irrelevant columns were dropped
(the raw paired columns, MinTemp, MaxTemp, Evaporation, WindDir9am,
WindDir3pm, Date), leaving **15 features** for modelling.

**Missing values** — Sunshine was imputed with its median; remaining
gaps were forward-filled.

**Encoding** — WindGustDir (16 categories) was ordinal-encoded; Location
(49 categories) was target-encoded to avoid a high-dimensional one-hot
expansion.

**Scaling** — StandardScaler was applied to all numerical features,
ensuring distance-based and gradient-based models operate on a common
scale.

**Split** — 70% training (5 082 samples), 30% validation (2 178 samples).

## 5. Classifiers

| Abbreviation | Algorithm |
|-------------|-----------|
| NB | Gaussian Naive Bayes |
| KNN | K-Nearest Neighbors |
| LR | Logistic Regression |
| MLP | Multi-Layer Perceptron |
| SVC | Support Vector Classifier |
| DT | Decision Tree |
| RF | Random Forest |

## 6. Results

### 6.1 Default Parameters

All classifiers were trained with their scikit-learn defaults (except
LR `max_iter=4000` and MLP `max_iter=1000` to ensure convergence).

| Rank | Model | F1 Score |
|------|-------|----------|
| 1 | **RF** | **0.8197** |
| 2 | LR | 0.8134 |
| 3 | SVC | 0.8066 |
| 4 | MLP | 0.8060 |
| 5 | NB | 0.8054 |
| 6 | KNN | 0.7987 |
| 7 | DT | 0.7691 |

Random Forest leads out-of-the-box. Its ensemble of decorrelated trees
handles mixed feature types and non-linear interactions well, explaining
its strong default performance. Decision Tree ranks last — a single tree
without depth control overfits the training data. KNN suffers in this
15-dimensional space where the notion of distance becomes less
discriminative.

### 6.2 After Hyperparameter Optimization

Grid search with 5-fold cross-validation was applied to each classifier.

| Rank | Model | F1 Score | Best Parameters |
|------|-------|----------|-----------------|
| 1 | **MLP** | **0.8212** | `hidden_layer_sizes=(50,), alpha=0.001, max_iter=1000` |
| 2 | RF | 0.8210 | `max_depth=20, n_estimators=100` |
| 3 | LR | 0.8154 | `C=10, max_iter=5000` |
| 4 | SVC | 0.8109 | `C=10, kernel=linear` |
| 5 | KNN | 0.8067 | `n_neighbors=9` |
| 6 | NB | 0.8054 | _(no tunable parameters)_ |
| 7 | DT | 0.7959 | `max_depth=10, min_samples_split=5` |

### 6.3 Analysis

The most notable shift is **MLP overtaking RF** after optimization.
This is expected: Random Forest already has excellent defaults and the
search grid (`n_estimators` ∈ {100, 200}, `max_depth` ∈ {None, 10, 20})
offers limited room for improvement. MLP, on the other hand, benefits
substantially from tuning — its default architecture and regularisation
are rarely optimal, and the grid search finds a smaller, better-regularised
network (`alpha` increased from 0.0001 to 0.001, layer size reduced from
100 to 50) that generalises better.

Other observations:

- **Decision Tree** improved the most (+0.027) after constraining depth
  and minimum split size, confirming that its default-parameter weakness
  was overfitting.
- **Naive Bayes** has no hyperparameters to tune and its score remains
  unchanged — its performance ceiling is limited by the conditional
  independence assumption.
- **KNN** improved by +0.008 after increasing k from 5 to 9, which
  smooths out noise in the 15-dimensional feature space.
- **SVC** with a linear kernel at C=10 outperformed the default RBF,
  suggesting the decision boundary is largely linear in the scaled
  feature space.
- The gap between the best and worst model narrowed from 0.051 to 0.025
  after optimization, showing that tuning helps weaker models more than
  already-strong ones.

## 7. Outputs

| File | Description |
|------|-------------|
| `output/correlation_matrix.png` | Feature correlation heatmap |
| `output/feature_distributions.png` | Histograms of all features |
| `output/model_comparison.png` | Bar chart — default-parameter F1 scores |
| `output/optimized_comparison.png` | Bar chart — optimized F1 scores |
| `output/eda_report.txt` | EDA summary |
| `output/preprocessing_report.txt` | Preprocessing details |
| `output/training_report.txt` | Default-parameter results |
| `output/optimization_report.txt` | Optimized results & best hyperparameters |
| `submission.csv` | Kaggle predictions (best default model) |
| `submission_optimized.csv` | Kaggle predictions (best optimized model) |

## Requirements

See [requirements.txt](requirements.txt).

Python 3.9+, scikit-learn, pandas, numpy, matplotlib, seaborn,
category-encoders, joblib.
