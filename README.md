# DeliveryIQ | Food Delivery ETA & Dynamic Fee Estimator

Applied Data Mining team project — Track C (Regression).

## Progress

- [x] Stage 1 — Data ingestion and hygiene
- [x] Stage 2 — Exploratory data analysis
- [x] Stage 3 — Feature engineering and data split
- [x] Stage 4 — Baseline training
- [x] Stage 5 — Model benchmarking
- [x] Stage 6 — Tuning and serialization
- [x] Stage 7a — Interactive app implemented and tested locally
- [ ] Stage 7b — Public deployment and live verification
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

## Stage 7: DeliveryIQ Pro — interactive application

[Streamlit application source](app.py) · [Pinned dependencies](requirements.txt) · [Theme configuration](.streamlit/config.toml)

DeliveryIQ Pro is a responsive academic decision-support dashboard. The Operations desk accepts all seven original input features and a configurable SLA target (30–120 minutes). It loads the existing fitted pipeline from `model.pkl`, so inference uses identical preprocessing and Ridge coefficients without retraining. The interface displays ETA, SLA warning, transparent demo fee breakdown, traffic what-if comparison, preset scenarios, CSV download, and a Model evidence tab with the benchmark and holdout metrics.

### Run locally

Use Python 3.13 and install the pinned environment in the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, if multiple Python versions are installed, use `py -3.13` in place of `python`.

### What the application calculates

- **ETA:** predicted delivery duration from the fitted Ridge regression pipeline.
- **SLA warning:** displayed when the predicted duration exceeds the selected target; this is not a delay probability or delivery guarantee.
- **Illustrative fee (BDT):** 40 base + 7 × distance (km) + traffic surcharge (Low 0, Medium 10, High 20) + weather surcharge (Clear 0, otherwise 10). The dataset has no actual fee target, so this is a transparent demonstration rule, not a trained fee model or real tariff.
- **Traffic what-if:** compares model estimates with traffic inputs changed and all other inputs held fixed. This describes model sensitivity, not a causal effect.

### Verified local testing

The delivered app was run against the exact exported pipeline; the default order returns **32.95 minutes** and **৳75.00**. All three held-out scenario presets returned their expected predictions without app errors. Desktop and mobile layouts were checked locally.

**Deployment status:** public Streamlit Community Cloud deployment and signed-out/live scenario verification are still pending. The app is an academic prototype, not a production system; it does not use real-time traffic feeds or guarantee SLA compliance. Validate on local operational data before production use.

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
| [app.py](app.py) | DeliveryIQ Pro interactive web application |
| [requirements.txt](requirements.txt) | Pinned deployment dependencies |
| [.streamlit/config.toml](.streamlit/config.toml) | Dashboard theme and app configuration |
| README.md | Documentation and results |

## Team handoff

To reproduce Stages 3–6, place `delivery_clean.csv` in the working directory, open `03_model_training.ipynb` in a compatible Python environment, and run all cells. The notebook regenerates the comparison CSV, diagnostics figure and serialized model.

**Next (Stages 7–8):** deploy `app.py` on Streamlit Community Cloud, verify public inference using the three held-out cases, and write the one-page executive business memo. Deployment and live app testing are not complete yet.
