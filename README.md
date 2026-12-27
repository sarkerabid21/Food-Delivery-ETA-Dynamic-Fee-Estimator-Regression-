# DeliveryIQ | Food Delivery ETA & Dynamic Fee Estimator

Applied Data Mining team project — Track C (Regression).

## Progress

- [x] Stage 1 — Data ingestion and hygiene
- [x] Stage 2 — Exploratory data analysis
- [x] Stage 3 — Feature engineering and data split
- [x] Stage 4 — Baseline training
- [x] Stage 5 — Model benchmarking
- [x] Stage 6 — Tuning and serialization
- [ ] Stage 7 — Interactive app and deployment
- [ ] Stage 8 — Executive business memo and test scenarios

## Stage 1: Data audit

[View the executed notebook](01_data_analysis.ipynb).

| Check | Observed result |
|---|---:|
| Dataset rows | 1,000 |
| Columns | 9 |
| Duplicate rows / order IDs | 0 / 0 |
| Missing target values | 0 |
| Rows retained | 1,000 |
| Missing weather, traffic, time of day, courier experience | 30 each (3% per feature) |

The target is `Delivery_Time_min`. `Order_ID` is retained for traceability but will not be used as a predictive feature. Feature imputation will be fitted only on training data to avoid leakage; longer delivery times are retained rather than assumed to be errors.

## Reproduce Stage 1

1. Download the [Food Delivery Time Prediction dataset](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) and extract `Food_Delivery_Times.csv`.
2. Open `01_data_analysis.ipynb` in Google Colab or Jupyter, upload/place the CSV in the notebook working directory, and run all cells.
3. The notebook creates `delivery_clean.csv` for subsequent stages. The team has also included a [cleaned CSV](delivery_clean.csv) for reproducibility. The original dataset source is linked above.

## Stage 2: Exploratory Data Analysis

[View the executed EDA notebook](02_eda.ipynb) · [Download the charts](eda_charts.png)

EDA uses 800 training records (80% of the dataset, random seed 283); the remaining 200 records are reserved for final model evaluation.

![Delivery time distribution, distance scatterplot, traffic boxplot and correlation heatmap](eda_charts.png)

### Traffic and delivery time

| Traffic level | Records with known traffic | Median ETA (min) | Mean ETA (min) |
|---|---:|---:|---:|
| Low | 312 | 51.50 | 53.00 |
| Medium | 306 | 54.00 | 56.12 |
| High | 156 | 65.00 | 65.15 |

The traffic summary excludes 26 training records with missing traffic values.

### Key findings and business implications

- **Distance:** Strong positive correlation with delivery duration (`r = 0.78`). Longer routes need realistic ETA estimates.
- **Traffic:** High-traffic orders averaged 12.15 minutes longer than low-traffic orders. Traffic-aware estimates could improve customer expectations.
- **Preparation time:** Positive correlation (`r = 0.28`). Consider kitchen readiness when estimating ETA.
- **Courier experience:** Weak negative correlation (`r = -0.09`). Experience alone is not a reliable predictor.
- **Delivery distribution:** Many deliveries take roughly 40–80 minutes, with a long right tail. A configurable delay warning can help surface unusually slow orders.

These observations are descriptive associations from the training sample, not proof of causation.

## Stage 3: Feature Engineering & Data Splitting

[View the executed model training notebook](03_model_training.ipynb).

| Check | Observed result |
|---|---:|
| Training data (80%) | 800 × 7 |
| Test data (20%) | 200 × 7 |
| Processed training data | 800 × 18 |
| Remaining missing values in processed training data | 0 |
| Random seed | 283 |

- Numerical features: median imputation followed by StandardScaler.
- Categorical features: most-frequent imputation followed by OneHotEncoder.
- `ColumnTransformer` combines 3 scaled numerical and 15 one-hot encoded features. The preprocessing steps are fitted on training data only; the final 200 test records remain held out.
- The target `Delivery_Time_min` and identifier `Order_ID` are excluded from the model inputs.

The notebook was reproduced using the repository's `delivery_clean.csv` with matching dimensions and zero remaining missing training values.

## Stage 4: Baseline Model

The baseline is multiple linear regression, evaluated with shuffled 5-fold cross-validation on the same 800 training rows (seed 283). The preprocessing pipeline is cloned and refitted inside each training fold so that validation data does not influence imputation, scaling, or encoding.

| Metric (mean CV) | Baseline |
|---|---:|
| MAE (min) | 6.71 |
| RMSE (min) | 10.71 |
| R² | 0.764 |

The baseline provides a reproducible reference for more complex models.

## Stage 5: Model Benchmarking

All four models use the same raw input features, train/holdout split, preprocessing pipeline and 5-fold CV strategy. Models are ranked by unrounded mean CV MAE, then RMSE.

| Model | MAE (min) ↓ | RMSE (min) ↓ | R² ↑ |
|---|---:|---:|---:|
| **Ridge Regression** | **6.706** | **10.709** | **0.764** |
| Linear Regression | 6.706 | 10.710 | 0.764 |
| Lasso Regression | 7.563 | 11.489 | 0.728 |
| Random Forest | 7.807 | 11.754 | 0.716 |

Ridge ranks first by unrounded CV MAE, although its advantage over Linear Regression is negligible. [Download full-precision model comparison](model_comparison.csv).

## Stage 6: Hyperparameter Tuning & Final Evaluation

Ridge was tuned using GridSearchCV with 5-fold CV and negative MAE scoring on training data only. The eight candidate alpha values were 0.001, 0.01, 0.1, 1, 5, 10, 50 and 100.

| Tuning result | Value |
|---|---:|
| Selected alpha | 1 |
| CV MAE before tuning (min) | 6.706 |
| CV MAE after tuning (min) | 6.706 |

The search retained the original regularization setting; it confirmed the baseline Ridge choice rather than improving its CV MAE.

### Untouched final test set (200 deliveries)

| Metric | Final Ridge |
|---|---:|
| MAE | **6.17 min** |
| RMSE | **10.14 min** |
| R² | **0.785** |

On this held-out sample, the mean absolute prediction error is 6.17 minutes and the model explains about 78.5% of variation in delivery duration. This is not a guarantee that each order's ETA will be within 6.17 minutes.

![Actual versus predicted delivery durations and residual plot](model_diagnostics.png)

Most predictions are reasonably close to the diagonal, but several long or unusual deliveries are substantially underestimated. Residuals are actual minus predicted time; large positive residuals indicate underestimated delivery duration. Business decisions should allow for such misses and retain a manual review path for unusual situations.

### Model export

The exported [model.pkl](model.pkl) contains the complete fitted preprocessing and Ridge pipeline. The executed notebook saves and reloads it with Joblib, then compares predictions over the holdout; the recorded result is `Prediction match: True`.

**Recorded training environment:** Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, Joblib 1.6.0. Use a compatible environment for deployment and verify prediction parity. Only load trusted serialized model files.

### Model input schema

| Input | Type |
|---|---|
| `Distance_km` | Numerical, km |
| `Preparation_Time_min` | Numerical, minutes |
| `Courier_Experience_yrs` | Numerical, years |
| `Weather` | Categorical |
| `Traffic_Level` | Categorical |
| `Time_of_Day` | Categorical |
| `Vehicle_Type` | Categorical |

## Repository structure

| File | Purpose |
|---|---|
| [01_data_analysis.ipynb](01_data_analysis.ipynb) | Data audit and cleaning |
| [02_eda.ipynb](02_eda.ipynb) | Training-set EDA and insights |
| [delivery_clean.csv](delivery_clean.csv) | Cleaned dataset |
| [eda_charts.png](eda_charts.png) | EDA visualization |
| [03_model_training.ipynb](03_model_training.ipynb) | Feature engineering, baseline, benchmark, tuning, final holdout evaluation and export |
| [model_comparison.csv](model_comparison.csv) | Full-precision cross-validation results |
| [model_diagnostics.png](model_diagnostics.png) | Final holdout plots |
| [model.pkl](model.pkl) | Fitted pipeline for ETA inference |
| README.md | Documentation and results |

## Team handoff

To reproduce Stages 3–6, place `delivery_clean.csv` in the working directory, open `03_model_training.ipynb` in a compatible Python environment, and run all cells. The notebook regenerates the comparison CSV, diagnostics figure and serialized model.

**Next (Stages 7–8):** create an interactive Streamlit app accepting the seven raw model inputs, verify deployed inference on three real holdout scenarios, and write the executive business memo. The project predicts delivery duration; the dataset has no delivery-fee target. Any future dynamic fee estimate must be clearly labeled as an illustrative business rule, not a learned fee prediction. Deployment and live app testing are not complete yet.
