# DeliveryIQ | Food Delivery ETA & Dynamic Fee Estimator

Applied Data Mining team project — Track C (Regression).

## Progress

- [x] Stage 1 — Data ingestion and hygiene
- [x] Stage 2 — Exploratory data analysis
- [ ] Stage 3 — Feature engineering and data split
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

## Team handoff

Next: perform feature engineering, leakage-safe preprocessing, and regression model training using the same fixed 80/20 split (seed 283). Compare Linear, Ridge, Lasso and Random Forest regressors before tuning the selected model. The trained ETA model and rule-based demo fee estimator will be added separately.
