# Dataset Instructions

Original Kaggle CSV files (`train.csv`, `test.csv`, `features.csv`, `stores.csv`) are excluded from version control via `.gitignore` to comply with Kaggle dataset distribution terms and keep the repository lightweight.

## How to Obtain the Dataset

1. Visit the Kaggle competition page: **Walmart Recruiting - Store Sales Forecasting** (`https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting/data`).
2. Accept the competition rules and download the archive.
3. Extract `train.csv`, `test.csv`, `features.csv`, and `stores.csv` into this `data/` directory.

## Reproducing the Analysis

Once the CSV files are placed in `data/`, run `notebooks/Walmart_Sales_Forecasting.ipynb` to reproduce:
- `artifacts/sales_forecasting_model.pkl`
- `artifacts/feature_columns.pkl`
- `artifacts/best_model_name.pkl`
- All 6 summary and prediction CSVs in `outputs/`
