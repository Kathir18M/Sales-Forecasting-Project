"""Backend utilities for loading trained model artifacts, CSV outputs, and filtering forecasts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
from sklearn.impute import SimpleImputer


def _ensure_sklearn_compat(model: Any) -> Any:
    """Apply lightweight compatibility shims for models pickled in scikit-learn 1.6.x."""
    if isinstance(model, SimpleImputer) and not hasattr(model, "_fill_dtype") and hasattr(model, "_fit_dtype"):
        model._fill_dtype = model._fit_dtype
    if hasattr(model, "steps"):
        for _, step in model.steps:
            _ensure_sklearn_compat(step)
    if hasattr(model, "transformers_"):
        for _, transformer, _ in model.transformers_:
            _ensure_sklearn_compat(transformer)
    return model


def _register_unpickle_shims() -> None:
    """Register missing internal classes when unpickling scikit-learn 1.6.x pipelines."""
    if not hasattr(_ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        _ct._RemainderColsList = _RemainderColsList


def load_model_artifacts(artifacts_dir: str | Path = "artifacts") -> dict[str, Any]:
    """Load the saved model, feature column list, and best model name without retraining."""
    base = Path(artifacts_dir)
    required = {
        "model": base / "sales_forecasting_model.pkl",
        "feature_columns": base / "feature_columns.pkl",
        "best_model_name": base / "best_model_name.pkl",
    }

    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        return {
            "ok": False,
            "error": f"Missing model artifact(s): {', '.join(missing)}",
            "model": None,
            "feature_columns": [],
            "best_model_name": "Unknown",
        }

    try:
        _register_unpickle_shims()
        model = joblib.load(required["model"])
        _ensure_sklearn_compat(model)
        feature_columns = list(joblib.load(required["feature_columns"]))
        best_model_name = str(joblib.load(required["best_model_name"]))
        return {
            "ok": True,
            "error": None,
            "model": model,
            "feature_columns": feature_columns,
            "best_model_name": best_model_name,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Unable to load model artifacts cleanly ({type(exc).__name__}).",
            "model": None,
            "feature_columns": [],
            "best_model_name": "Unknown",
        }


EXPECTED_OUTPUT_SCHEMAS: dict[str, list[str]] = {
    "model_comparison": ["Model", "MAE", "RMSE", "R2", "WMAE"],
    "forecast_results": ["Store", "Dept", "Date", "Predicted_Weekly_Sales", "IsHoliday", "Id"],
    "historical_weekly_sales": ["Date", "Weekly_Sales"],
    "store_summary": ["Store", "Total_Sales", "Average_Sales"],
    "department_summary": ["Dept", "Total_Sales", "Average_Sales"],
    "validation_predictions": [
        "Store",
        "Dept",
        "Date",
        "IsHoliday",
        "Actual_Sales",
        "Predicted_Sales",
        "Absolute_Error",
    ],
}


def validate_dataframe(df: pd.DataFrame, required_columns: list[str], name: str) -> tuple[bool, str | None]:
    """Validate that a DataFrame is non-empty and contains all required columns."""
    if df is None or df.empty:
        return False, f"Dataset '{name}' is empty."
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        return False, f"Dataset '{name}' is missing required column(s): {', '.join(missing_cols)}"
    return True, None


def load_csv_outputs(outputs_dir: str | Path = "outputs") -> dict[str, Any]:
    """Load and validate all exported CSV files from the outputs directory."""
    base = Path(outputs_dir)
    data: dict[str, pd.DataFrame] = {}
    errors: list[str] = []

    for key, required_cols in EXPECTED_OUTPUT_SCHEMAS.items():
        path = base / f"{key}.csv"
        if not path.exists():
            errors.append(f"Missing output file: {path}")
            continue
        try:
            df = pd.read_csv(path)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.dropna(subset=["Date"])
            ok, err = validate_dataframe(df, required_cols, key)
            if not ok and err:
                errors.append(err)
            else:
                data[key] = df
        except Exception as exc:
            errors.append(f"Failed to read {path.name} ({type(exc).__name__}).")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "data": data,
    }


def load_store_metadata(data_dir: str | Path = "data") -> pd.DataFrame | None:
    """Optionally load store Type and Size metadata if data/stores.csv is available locally."""
    path = Path(data_dir) / "stores.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if {"Store", "Type", "Size"}.issubset(df.columns):
            return df[["Store", "Type", "Size"]].copy()
    except Exception:
        return None
    return None


def predict_with_saved_model(
    model: Any,
    feature_columns: list[str],
    input_df: pd.DataFrame,
) -> np.ndarray:
    """Run inference using the saved model while preserving exact feature ordering."""
    missing = [col for col in feature_columns if col not in input_df.columns]
    if missing:
        raise ValueError(f"Input data missing required feature columns: {', '.join(missing)}")
    ordered = input_df[feature_columns]
    preds = np.asarray(model.predict(ordered), dtype=float)
    return np.maximum(preds, 0.0)


def filter_forecasts(
    forecast_df: pd.DataFrame,
    stores: list[int] | None = None,
    depts: list[int] | None = None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    holiday_filter: str = "All",
    sort_by: str = "Predicted_Weekly_Sales",
    ascending: bool = False,
) -> pd.DataFrame:
    """Filter and sort forecast_results DataFrame based on user selections."""
    if forecast_df is None or forecast_df.empty:
        return pd.DataFrame()

    filtered = forecast_df.copy()

    if stores:
        filtered = filtered[filtered["Store"].isin(stores)]
    if depts:
        filtered = filtered[filtered["Dept"].isin(depts)]
    if date_range and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[(filtered["Date"] >= start_dt) & (filtered["Date"] <= end_dt)]
    if holiday_filter == "Holiday Weeks Only":
        filtered = filtered[filtered["IsHoliday"].astype(bool)]
    elif holiday_filter == "Non-Holiday Weeks Only":
        filtered = filtered[~filtered["IsHoliday"].astype(bool)]

    if sort_by in filtered.columns:
        filtered = filtered.sort_values(by=sort_by, ascending=ascending)

    return filtered.reset_index(drop=True)


def export_dataframe_csv(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")
