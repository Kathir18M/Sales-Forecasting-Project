"""Business intelligence calculations and interactive Plotly visualizations."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "purple": "#8B5CF6",
}


def _apply_theme(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply consistent, light- and dark-friendly styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified" if len(fig.data) > 0 and fig.data[0].type == "scatter" else "closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def calculate_executive_kpis(
    historical_weekly: pd.DataFrame,
    store_summary: pd.DataFrame,
    department_summary: pd.DataFrame,
    forecast_results: pd.DataFrame,
    best_model_name: str,
) -> dict[str, Any]:
    """Compute executive KPIs strictly from actual project outputs."""
    total_historical_sales = float(historical_weekly["Weekly_Sales"].sum()) if not historical_weekly.empty else 0.0
    avg_weekly_network_sales = float(historical_weekly["Weekly_Sales"].mean()) if not historical_weekly.empty else 0.0
    avg_store_dept_weekly = float(store_summary["Average_Sales"].mean()) if not store_summary.empty else 0.0
    num_stores = int(store_summary["Store"].nunique()) if not store_summary.empty else 0
    num_depts = int(department_summary["Dept"].nunique()) if not department_summary.empty else 0
    total_forecasted_sales = (
        float(forecast_results["Predicted_Weekly_Sales"].sum()) if not forecast_results.empty else 0.0
    )
    num_forecast_records = int(len(forecast_results)) if forecast_results is not None else 0

    return {
        "total_historical_sales": total_historical_sales,
        "avg_weekly_network_sales": avg_weekly_network_sales,
        "avg_store_dept_weekly": avg_store_dept_weekly,
        "num_stores": num_stores,
        "num_depts": num_depts,
        "total_forecasted_sales": total_forecasted_sales,
        "num_forecast_records": num_forecast_records,
        "selected_model": best_model_name,
    }


def compute_monthly_sales(historical_weekly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate weekly network sales by calendar month."""
    if historical_weekly.empty:
        return pd.DataFrame(columns=["Month_Num", "Month_Name", "Total_Sales", "Average_Weekly_Sales"])
    df = historical_weekly.copy()
    df["Month_Num"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    monthly = (
        df.groupby(["Month_Num", "Month_Name"], as_index=False)
        .agg(Total_Sales=("Weekly_Sales", "sum"), Average_Weekly_Sales=("Weekly_Sales", "mean"))
        .sort_values("Month_Num")
    )
    return monthly


def compute_store_type_summary(
    store_summary: pd.DataFrame,
    store_metadata: pd.DataFrame | None,
) -> pd.DataFrame:
    """Aggregate store sales by store Type (A, B, C) when store metadata is available."""
    if store_summary.empty or store_metadata is None or store_metadata.empty:
        return pd.DataFrame()
    merged = store_summary.merge(store_metadata, on="Store", how="inner")
    if merged.empty:
        return pd.DataFrame()
    return (
        merged.groupby("Type", as_index=False)
        .agg(
            Store_Count=("Store", "nunique"),
            Total_Sales=("Total_Sales", "sum"),
            Average_Store_Sales=("Total_Sales", "mean"),
            Average_Record_Sales=("Average_Sales", "mean"),
        )
        .sort_values("Total_Sales", ascending=False)
    )


def plot_weekly_sales_trend(historical_weekly: pd.DataFrame, title: str = "Historical Weekly Sales Trend") -> go.Figure:
    """Create interactive weekly sales line chart."""
    fig = px.line(
        historical_weekly.sort_values("Date"),
        x="Date",
        y="Weekly_Sales",
        labels={"Date": "Week", "Weekly_Sales": "Total Weekly Sales ($)"},
        color_discrete_sequence=[PALETTE["primary"]],
    )
    fig.update_traces(hovertemplate="Week: %{x|%Y-%m-%d}<br>Sales: $%{y:,.2f}<extra></extra>")
    return _apply_theme(fig, title)


def plot_monthly_sales(monthly_df: pd.DataFrame) -> go.Figure:
    """Create interactive monthly sales bar chart."""
    fig = px.bar(
        monthly_df,
        x="Month_Name",
        y="Total_Sales",
        text_auto=".2s",
        labels={"Month_Name": "Month", "Total_Sales": "Total Sales ($)"},
        color="Total_Sales",
        color_continuous_scale="Blues",
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(hovertemplate="Month: %{x}<br>Total Sales: $%{y:,.2f}<extra></extra>")
    return _apply_theme(fig, "Monthly Historical Sales Analysis")


def plot_store_performance(store_summary: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create horizontal bar chart for top N stores by total sales."""
    top_df = store_summary.sort_values("Total_Sales", ascending=False).head(top_n).copy()
    top_df["Store_Label"] = "Store " + top_df["Store"].astype(str)
    top_df = top_df.sort_values("Total_Sales", ascending=True)
    fig = px.bar(
        top_df,
        x="Total_Sales",
        y="Store_Label",
        orientation="h",
        labels={"Total_Sales": "Total Sales ($)", "Store_Label": "Store"},
        color="Total_Sales",
        color_continuous_scale="Teal",
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(hovertemplate="%{y}<br>Total Sales: $%{x:,.2f}<extra></extra>")
    return _apply_theme(fig, f"Top {top_n} Stores by Historical Total Sales")


def plot_department_performance(dept_summary: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create horizontal bar chart for top N departments by total sales."""
    top_df = dept_summary.sort_values("Total_Sales", ascending=False).head(top_n).copy()
    top_df["Dept_Label"] = "Dept " + top_df["Dept"].astype(str)
    top_df = top_df.sort_values("Total_Sales", ascending=True)
    fig = px.bar(
        top_df,
        x="Total_Sales",
        y="Dept_Label",
        orientation="h",
        labels={"Total_Sales": "Total Sales ($)", "Dept_Label": "Department"},
        color="Total_Sales",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(hovertemplate="%{y}<br>Total Sales: $%{x:,.2f}<extra></extra>")
    return _apply_theme(fig, f"Top {top_n} Departments by Historical Total Sales")


def plot_store_type_comparison(type_df: pd.DataFrame) -> go.Figure:
    """Create store type comparison bar chart."""
    fig = px.bar(
        type_df,
        x="Type",
        y="Total_Sales",
        color="Type",
        text="Store_Count",
        labels={"Type": "Store Type", "Total_Sales": "Total Historical Sales ($)", "Store_Count": "Stores"},
        color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]],
    )
    fig.update_traces(
        texttemplate="%{text} stores",
        textposition="outside",
        hovertemplate="Type %{x}<br>Total Sales: $%{y:,.2f}<extra></extra>",
    )
    return _apply_theme(fig, "Store Type Performance Comparison")


def plot_holiday_comparison(df: pd.DataFrame, sales_col: str, title: str) -> go.Figure:
    """Compare average weekly sales for holiday vs non-holiday weeks."""
    grouped = (
        df.assign(Period=df["IsHoliday"].astype(bool).map({True: "Holiday Week", False: "Non-Holiday Week"}))
        .groupby("Period", as_index=False)[sales_col]
        .agg(Average_Sales="mean", Total_Sales="sum", Records="count")
    )
    fig = px.bar(
        grouped,
        x="Period",
        y="Average_Sales",
        color="Period",
        text_auto="$,.0f",
        labels={"Period": "Week Type", "Average_Sales": "Average Weekly Sales ($)"},
        color_discrete_map={"Holiday Week": PALETTE["warning"], "Non-Holiday Week": PALETTE["primary"]},
    )
    fig.update_traces(hovertemplate="%{x}<br>Avg Sales: $%{y:,.2f}<extra></extra>")
    return _apply_theme(fig, title)


def plot_forecast_trend(
    forecast_df: pd.DataFrame,
    historical_df: pd.DataFrame | None = None,
    title: str = "Forecasted Weekly Sales Trend",
) -> go.Figure:
    """Plot predicted weekly sales trend, optionally alongside historical sales for comparison."""
    future_weekly = (
        forecast_df.groupby("Date", as_index=False)["Predicted_Weekly_Sales"]
        .sum()
        .sort_values("Date")
    )

    fig = go.Figure()
    if historical_df is not None and not historical_df.empty:
        hist_col = "Weekly_Sales" if "Weekly_Sales" in historical_df.columns else "Actual_Sales"
        hist_weekly = (
            historical_df.groupby("Date", as_index=False)[hist_col]
            .sum()
            .sort_values("Date")
        )
        fig.add_trace(
            go.Scatter(
                x=hist_weekly["Date"],
                y=hist_weekly[hist_col],
                mode="lines",
                name="Historical / Validation Actual",
                line=dict(color=PALETTE["primary"], width=2.5),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Actual: $%{y:,.2f}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=future_weekly["Date"],
            y=future_weekly["Predicted_Weekly_Sales"],
            mode="lines+markers",
            name="Predicted Sales (Forecast)",
            line=dict(color=PALETTE["accent"], width=2.5, dash="dash"),
            marker=dict(size=6),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Predicted: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Date", yaxis_title="Weekly Sales ($)")
    return _apply_theme(fig, title)


def plot_model_comparison(comparison_df: pd.DataFrame, metric: str = "WMAE") -> go.Figure:
    """Create model comparison bar chart for a chosen evaluation metric."""
    fig = px.bar(
        comparison_df,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".4f" if metric == "R2" else ",.2f",
        labels={"Model": "Machine Learning Model", metric: metric},
        color_discrete_sequence=[PALETTE["primary"], PALETTE["purple"]],
    )
    fig.update_traces(hovertemplate="%{x}<br>" + metric + ": %{y:,.4f}<extra></extra>")
    return _apply_theme(fig, f"Model Comparison – {metric}")


def plot_actual_vs_predicted(validation_df: pd.DataFrame, sample_n: int = 5000) -> go.Figure:
    """Scatter plot of actual vs predicted validation sales with y=x reference line."""
    plot_df = validation_df
    if len(validation_df) > sample_n:
        plot_df = validation_df.sample(n=sample_n, random_state=42)

    max_val = float(max(plot_df["Actual_Sales"].max(), plot_df["Predicted_Sales"].max()))
    min_val = float(min(plot_df["Actual_Sales"].min(), plot_df["Predicted_Sales"].min()))

    fig = px.scatter(
        plot_df,
        x="Actual_Sales",
        y="Predicted_Sales",
        opacity=0.45,
        labels={"Actual_Sales": "Actual Weekly Sales ($)", "Predicted_Sales": "Predicted Weekly Sales ($)"},
        color_discrete_sequence=[PALETTE["secondary"]],
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Perfect Prediction (y = x)",
            line=dict(color=PALETTE["danger"], dash="dash", width=2),
        )
    )
    return _apply_theme(fig, f"Actual vs Predicted Sales (Validation Sample: {len(plot_df):,} rows)")


def plot_error_distribution(validation_df: pd.DataFrame) -> go.Figure:
    """Histogram of validation absolute prediction errors."""
    p99 = float(validation_df["Absolute_Error"].quantile(0.99))
    clipped = validation_df[validation_df["Absolute_Error"] <= p99]
    fig = px.histogram(
        clipped,
        x="Absolute_Error",
        nbins=50,
        labels={"Absolute_Error": "Absolute Error ($)"},
        color_discrete_sequence=[PALETTE["warning"]],
    )
    return _apply_theme(fig, "Validation Absolute Error Distribution (up to 99th Percentile)")


def plot_sales_distribution(
    df: pd.DataFrame,
    value_col: str,
    title: str = "Sales Distribution",
    xaxis_title: str = "Weekly Sales ($)",
) -> go.Figure:
    """Histogram of sales distribution."""
    p99 = float(df[value_col].quantile(0.99))
    clipped = df[df[value_col] <= p99]
    fig = px.histogram(
        clipped,
        x=value_col,
        nbins=50,
        labels={value_col: xaxis_title},
        color_discrete_sequence=[PALETTE["primary"]],
    )
    return _apply_theme(fig, title)
