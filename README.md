# Sales Forecasting and Business Intelligence using Machine Learning

Machine Learning Powered Retail Sales Prediction and Analytics built on the Walmart Store Sales Forecasting dataset.

## Project Overview

This project transforms a Google Colab machine learning workflow (`notebooks/Walmart_Sales_Forecasting.ipynb`) into a modular Python and Streamlit Business Intelligence application. It combines historical retail sales analytics, chronological model validation, and future weekly sales forecasting across 45 Walmart stores and 81 departments.

## Business Problem

Retailers experience substantial weekly demand fluctuations driven by store size, department mix, seasonal cycles, promotional markdowns, and major retail holidays. Inaccurate forecasts lead to either stockouts during peak demand or excess inventory holding costs.

## Objectives

- Analyze historical weekly sales trends across stores, departments, months, and holiday periods.
- Engineer calendar and retail features and train tree-based regression models.
- Evaluate models using chronological time-series validation and Walmart's Weighted Mean Absolute Error (WMAE).
- Provide an interactive 7-page Streamlit & Plotly dashboard for executives, analysts, and planners.

## Dataset Source & Features

- **Source:** Kaggle – *Walmart Recruiting: Store Sales Forecasting* (`train.csv`, `test.csv`, `features.csv`, `stores.csv`).
- **Training Records:** 421,570 rows | **Test/Forecast Records:** 115,064 rows.
- **Model Features (20):** `Store`, `Dept`, `IsHoliday`, `Temperature`, `Fuel_Price`, `MarkDown1`, `MarkDown2`, `MarkDown3`, `MarkDown4`, `MarkDown5`, `CPI`, `Unemployment`, `Type`, `Size`, `Year`, `Month`, `Week`, `Quarter`, `Day`, `DayOfWeek`.

## Data Cleaning & Feature Engineering

- Converted `Date` columns to `datetime` and left-merged `features.csv` and `stores.csv` onto `train.csv` and `test.csv` on `Store` and `Date`.
- Extracted `Year`, `Month`, `Week`, `Quarter`, `Day`, and `DayOfWeek` from `Date`.
- Filled missing `MarkDown1`–`MarkDown5` values with `0`, and handled remaining numeric/categorical missing values inside a `scikit-learn` `ColumnTransformer` (`SimpleImputer` + `OrdinalEncoder`).

## Exploratory Data Analysis

- **Total Historical Sales:** \$6,737,218,987.11 across 143 historical weeks.
- **Average Store-Department Weekly Sales:** \$15,981.26 (max: \$693,099.36).
- **Network Scope:** 45 stores and 81 departments with strong seasonal peaks in November–December and holiday weeks.

## Machine Learning & Chronological Validation

- **Validation Strategy:** Chronological holdout of the final 12 weeks (`2012-08-10` onward; 386,007 training rows, 35,563 validation rows) to prevent future data leakage.
- **Evaluation Metrics (from `outputs/model_comparison.csv`):**

| Model | MAE | RMSE | R² | WMAE |
|---|---:|---:|---:|---:|
| **Random Forest** | **1,598.87** | **3,152.26** | **0.9793** | **1,627.03** |
| HistGradientBoosting | 3,768.07 | 6,035.56 | 0.9241 | 3,844.46 |

- **Selected Model:** `Random Forest` (lowest WMAE with 5x holiday week weighting), retrained on the full training dataset and saved to `artifacts/sales_forecasting_model.pkl`.
- **Forecasting Results:** Generated 115,064 non-negative future weekly sales predictions in `outputs/forecast_results.csv`.

## Technology Stack

- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn

## Project Architecture

```text
Sales-Forecasting-Project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── README.md
├── artifacts/
│   ├── sales_forecasting_model.pkl
│   ├── feature_columns.pkl
│   └── best_model_name.pkl
├── notebooks/
│   └── Walmart_Sales_Forecasting.ipynb
├── outputs/
│   ├── model_comparison.csv
│   ├── forecast_results.csv
│   ├── historical_weekly_sales.csv
│   ├── store_summary.csv
│   ├── department_summary.csv
│   └── validation_predictions.csv
├── src/
│   ├── __init__.py
│   ├── forecasting.py
│   └── analytics.py
└── screenshots/
```

## Installation & Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dashboard Screenshots

Add captured screenshots of the running dashboard to the `screenshots/` directory (e.g., Executive Overview, Sales Analytics, Sales Forecasting, Batch Forecast Analysis, Model Performance).

## Limitations & Future Enhancements

- **Limitations:** Forecasts depend on future covariates provided in `test.csv` and do not use recursive lag features.
- **Future Enhancements:** Add lag/rolling features, prediction intervals, automated retraining, and Store/Dept anomaly alerts.

## Author

Project owner: Repository maintainer (see commit history).
