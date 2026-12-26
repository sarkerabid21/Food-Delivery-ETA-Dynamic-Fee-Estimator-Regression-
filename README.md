# DeliveryIQ | Food Delivery ETA & Dynamic Fee Estimator

Applied Data Mining team project — Track C (Regression).

## Progress

- [x] Stage 1 — Data ingestion and hygiene
- [x] Stage 2 — Exploratory data analysis
- [x] Stage 3 — Feature engineering and data split
- [ ] Stage 4 — Baseline training
- [ ] Stage 5 — Model benchmarking
- [ ] Stage 6 — Tuning and serialization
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

## Team handoff

Next: train the Linear Regression baseline, then benchmark Ridge, Lasso and Random Forest on the same training split with cross-validation. Tune the selected model and evaluate it on the held-out test set before exporting the complete trained pipeline.
