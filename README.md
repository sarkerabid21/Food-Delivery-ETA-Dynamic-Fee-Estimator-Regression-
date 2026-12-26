# DeliveryIQ | Food Delivery ETA & Dynamic Fee Estimator

Applied Data Mining team project — Track C (Regression).

## Progress

- [x] Stage 1 — Data ingestion and hygiene
- [ ] Stage 2 — Exploratory data analysis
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
3. The notebook creates `delivery_clean.csv` for subsequent stages. The source CSV is not redistributed here; teammates can reproduce it from the cited source.

## Team handoff

Next: use `delivery_clean.csv` to generate chart-backed EDA insights in `02_eda.ipynb`. Preserve the fixed split seed `283` for the later modeling stages. The trained ETA model and rule-based demo fee estimator will be added separately.
