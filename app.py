"""Streamlit application for Sales Forecasting & Business Intelligence."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics import (
    calculate_executive_kpis,
    compute_monthly_sales,
    compute_store_type_summary,
    plot_actual_vs_predicted,
    plot_department_performance,
    plot_error_distribution,
    plot_forecast_trend,
    plot_holiday_comparison,
    plot_model_comparison,
    plot_monthly_sales,
    plot_sales_distribution,
    plot_store_performance,
    plot_store_type_comparison,
    plot_weekly_sales_trend,
)
from src.forecasting import (
    export_dataframe_csv,
    filter_forecasts,
    load_csv_outputs,
    load_model_artifacts,
    load_store_metadata,
)

st.set_page_config(
    page_title="Sales Forecasting & Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light- and dark-friendly styling using translucent borders/cards
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.85;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .section-tag {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.3);
        margin-bottom: 0.5rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        background-color: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained model artifacts...")
def get_model_artifacts():
    return load_model_artifacts("artifacts")


@st.cache_data(show_spinner="Loading project datasets...")
def get_outputs():
    return load_csv_outputs("outputs")


@st.cache_data
def get_store_metadata():
    return load_store_metadata("data")


def format_currency(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.2f}"


# Header
st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">SALES FORECASTING &amp; BUSINESS INTELLIGENCE</p>
        <p class="hero-subtitle">Machine Learning Powered Retail Sales Prediction and Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load artifacts and CSV outputs safely
artifact_state = get_model_artifacts()
output_state = get_outputs()
store_metadata = get_store_metadata()

# Sidebar navigation
with st.sidebar:
    st.header("Navigation")
    pages = [
        "Executive Overview",
        "Sales Analytics",
        "Sales Forecasting",
        "Batch Forecast Analysis",
        "Model Performance",
        "Business Insights",
        "About Project",
    ]
    selected_page = st.radio("Select Page", pages, label_visibility="collapsed", key="nav_page")

    st.divider()
    st.subheader("System Status")
    if artifact_state["ok"]:
        st.success(f"Model: {artifact_state['best_model_name']}")
        st.caption(f"Features: {len(artifact_state['feature_columns'])} columns")
    else:
        st.warning("Model artifact issue detected")

    if output_state["ok"]:
        st.success("All 6 output datasets loaded")
    else:
        st.error("Missing or invalid output files")

if not output_state["ok"]:
    st.error("Required output files could not be loaded:")
    for err in output_state["errors"]:
        st.write(f"- {err}")
    st.info("Ensure all CSV files in `outputs/` are generated from the notebook pipeline before running the dashboard.")
    st.stop()

if not artifact_state["ok"]:
    st.warning(f"Model artifact notice: {artifact_state['error']}")

data = output_state["data"]
historical_weekly = data["historical_weekly_sales"]
store_summary = data["store_summary"]
dept_summary = data["department_summary"]
forecast_results = data["forecast_results"]
model_comparison = data["model_comparison"]
validation_preds = data["validation_predictions"]
best_model_name = artifact_state["best_model_name"] if artifact_state["ok"] else str(
    model_comparison.loc[model_comparison["WMAE"].idxmin(), "Model"]
)


# ---------------------------------------------------------------------------
# PAGE 1 – EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
if selected_page == "Executive Overview":
    st.subheader("Executive Overview")
    kpis = calculate_executive_kpis(
        historical_weekly, store_summary, dept_summary, forecast_results, best_model_name
    )

    st.markdown('<span class="section-tag">HISTORICAL PERFORMANCE (ACTUALS)</span>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Historical Sales", format_currency(kpis["total_historical_sales"]))
    c2.metric(
        "Avg Network Weekly Sales",
        format_currency(kpis["avg_weekly_network_sales"]),
        help="Average total sales across all stores per week",
    )
    c3.metric("Number of Stores", f"{kpis['num_stores']:,}")
    c4.metric("Number of Departments", f"{kpis['num_depts']:,}")

    st.markdown('<span class="section-tag">FUTURE FORECASTS (ML PREDICTIONS)</span>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Total Forecasted Sales", format_currency(kpis["total_forecasted_sales"]))
    f2.metric("Forecast Records", f"{kpis['num_forecast_records']:,}")
    f3.metric("Selected ML Model", kpis["selected_model"])
    f4.metric(
        "Avg Store-Dept Weekly (Hist.)",
        format_currency(kpis["avg_store_dept_weekly"]),
        help="Average weekly sales per store-department record",
    )

    st.info(
        "Note: Historical metrics reflect confirmed past sales, whereas forecasted figures are machine learning "
        "estimates generated from saved model predictions."
    )

    st.plotly_chart(
        plot_forecast_trend(
            forecast_results,
            historical_weekly,
            title="Historical Weekly Sales vs. Forecasted Weekly Sales",
        ),
        use_container_width=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_store_performance(store_summary, top_n=10), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_department_performance(dept_summary, top_n=10), use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 2 – SALES ANALYTICS
# ---------------------------------------------------------------------------
elif selected_page == "Sales Analytics":
    st.subheader("Sales Analytics")

    all_stores = sorted(store_summary["Store"].unique().tolist())
    all_depts = sorted(dept_summary["Dept"].unique().tolist())
    min_date = historical_weekly["Date"].min().date()
    max_date = historical_weekly["Date"].max().date()

    with st.expander("Analytics Filters", expanded=True):
        fc1, fc2, fc3 = st.columns(3)
        selected_stores = fc1.multiselect("Filter Stores", options=all_stores, default=[])
        selected_depts = fc2.multiselect("Filter Departments", options=all_depts, default=[])
        date_range = fc3.date_input(
            "Historical Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_dt, end_dt = pd.to_datetime(min_date), pd.to_datetime(max_date)

    hist_filtered = historical_weekly[
        (historical_weekly["Date"] >= start_dt) & (historical_weekly["Date"] <= end_dt)
    ].copy()
    store_filtered = store_summary[store_summary["Store"].isin(selected_stores)] if selected_stores else store_summary
    dept_filtered = dept_summary[dept_summary["Dept"].isin(selected_depts)] if selected_depts else dept_summary

    val_filtered = validation_preds.copy()
    if selected_stores:
        val_filtered = val_filtered[val_filtered["Store"].isin(selected_stores)]
    if selected_depts:
        val_filtered = val_filtered[val_filtered["Dept"].isin(selected_depts)]

    if hist_filtered.empty or store_filtered.empty or dept_filtered.empty:
        st.warning("No records match the selected filters. Please broaden your selection.")
    else:
        st.plotly_chart(plot_weekly_sales_trend(hist_filtered), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            monthly_df = compute_monthly_sales(hist_filtered)
            st.plotly_chart(plot_monthly_sales(monthly_df), use_container_width=True)
        with col2:
            if not val_filtered.empty:
                st.plotly_chart(
                    plot_holiday_comparison(
                        val_filtered,
                        sales_col="Actual_Sales",
                        title="Holiday vs. Non-Holiday Sales (Validation Actuals)",
                    ),
                    use_container_width=True,
                )
            else:
                st.info("No validation records match the selected Store/Department filter for holiday comparison.")

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(plot_store_performance(store_filtered, top_n=10), use_container_width=True)
        with col4:
            st.plotly_chart(plot_department_performance(dept_filtered, top_n=10), use_container_width=True)

        col5, col6 = st.columns(2)
        with col5:
            type_df = compute_store_type_summary(store_filtered, store_metadata)
            if not type_df.empty:
                st.plotly_chart(plot_store_type_comparison(type_df), use_container_width=True)
            else:
                st.info("Store type metadata (`data/stores.csv`) is not available in this deployment.")
        with col6:
            if not val_filtered.empty:
                st.plotly_chart(
                    plot_sales_distribution(
                        val_filtered,
                        value_col="Actual_Sales",
                        title="Weekly Sales Distribution (Store-Department Level)",
                    ),
                    use_container_width=True,
                )

        with st.expander("Store & Department Summary Tables"):
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Top 10 Stores**")
                st.dataframe(
                    store_filtered.sort_values("Total_Sales", ascending=False).head(10),
                    use_container_width=True,
                    hide_index=True,
                )
            with t2:
                st.markdown("**Top 10 Departments**")
                st.dataframe(
                    dept_filtered.sort_values("Total_Sales", ascending=False).head(10),
                    use_container_width=True,
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# PAGE 3 – SALES FORECASTING
# ---------------------------------------------------------------------------
elif selected_page == "Sales Forecasting":
    st.subheader("Interactive Sales Forecasting")
    st.warning(
        "Important: Predicted sales shown below are machine learning estimates generated from saved forecast "
        "results (`outputs/forecast_results.csv`), not actual confirmed sales."
    )

    avail_stores = sorted(forecast_results["Store"].unique().tolist())
    col_s, col_d, col_dt = st.columns(3)
    sel_store = col_s.selectbox("Select Store", avail_stores)

    store_forecasts = forecast_results[forecast_results["Store"] == sel_store]
    avail_depts = sorted(store_forecasts["Dept"].unique().tolist())
    if not avail_depts:
        st.warning("No forecast records available for the selected store.")
        st.stop()

    sel_dept = col_d.selectbox("Select Department", avail_depts)
    pair_forecasts = store_forecasts[store_forecasts["Dept"] == sel_dept].sort_values("Date")
    avail_dates = pair_forecasts["Date"].dt.strftime("%Y-%m-%d").tolist()
    if not avail_dates:
        st.warning("No forecast dates available for the selected Store and Department.")
        st.stop()

    sel_date_str = col_dt.selectbox("Select Forecast Date", avail_dates)
    selected_row = pair_forecasts[pair_forecasts["Date"].dt.strftime("%Y-%m-%d") == sel_date_str].iloc[0]

    pair_val_hist = validation_preds[
        (validation_preds["Store"] == sel_store) & (validation_preds["Dept"] == sel_dept)
    ].sort_values("Date")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Weekly Sales", f"${selected_row['Predicted_Weekly_Sales']:,.2f}")
    m2.metric("Holiday Week", "Yes" if bool(selected_row["IsHoliday"]) else "No")
    hist_avg = float(pair_val_hist["Actual_Sales"].mean()) if not pair_val_hist.empty else None
    m3.metric(
        "Recent Validation Avg",
        f"${hist_avg:,.2f}" if hist_avg is not None else "N/A",
        help="Average actual weekly sales during the 12-week validation window for this Store & Dept",
    )
    m4.metric("Total Horizon Forecast", f"${pair_forecasts['Predicted_Weekly_Sales'].sum():,.2f}")

    st.plotly_chart(
        plot_forecast_trend(
            pair_forecasts,
            pair_val_hist if not pair_val_hist.empty else None,
            title=f"Store {sel_store} – Department {sel_dept}: Historical Validation vs. Forecast Trend",
        ),
        use_container_width=True,
    )

    with st.expander("View Forecast & Historical Comparison Table"):
        display_fc = pair_forecasts[["Id", "Store", "Dept", "Date", "IsHoliday", "Predicted_Weekly_Sales"]].copy()
        display_fc["Date"] = display_fc["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_fc, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 4 – BATCH FORECAST ANALYSIS
# ---------------------------------------------------------------------------
elif selected_page == "Batch Forecast Analysis":
    st.subheader("Batch Forecast Analysis")
    st.caption("Filter, sort, inspect extremes, and export future sales predictions.")

    fc_min_date = forecast_results["Date"].min().date()
    fc_max_date = forecast_results["Date"].max().date()

    with st.expander("Batch Filter & Sort Controls", expanded=True):
        b1, b2, b3, b4 = st.columns(4)
        b_stores = b1.multiselect("Stores", options=sorted(forecast_results["Store"].unique().tolist()), default=[])
        b_depts = b2.multiselect("Departments", options=sorted(forecast_results["Dept"].unique().tolist()), default=[])
        b_dates = b3.date_input(
            "Forecast Date Range",
            value=(fc_min_date, fc_max_date),
            min_value=fc_min_date,
            max_value=fc_max_date,
        )
        b_holiday = b4.selectbox("Holiday Filter", ["All", "Holiday Weeks Only", "Non-Holiday Weeks Only"])

        s1, s2 = st.columns(2)
        sort_col = s1.selectbox(
            "Sort By",
            ["Predicted_Weekly_Sales", "Date", "Store", "Dept"],
            index=0,
        )
        sort_order = s2.radio("Sort Direction", ["Descending", "Ascending"], horizontal=True)

    date_tuple = b_dates if isinstance(b_dates, (list, tuple)) and len(b_dates) == 2 else (fc_min_date, fc_max_date)
    filtered_fc = filter_forecasts(
        forecast_results,
        stores=b_stores,
        depts=b_depts,
        date_range=(pd.to_datetime(date_tuple[0]), pd.to_datetime(date_tuple[1])),
        holiday_filter=b_holiday,
        sort_by=sort_col,
        ascending=(sort_order == "Ascending"),
    )

    if filtered_fc.empty:
        st.warning("No forecast records match your current filter criteria.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtered Records", f"{len(filtered_fc):,}")
        k2.metric("Total Predicted Sales", format_currency(float(filtered_fc["Predicted_Weekly_Sales"].sum())))
        k3.metric("Highest Predicted Sale", f"${filtered_fc['Predicted_Weekly_Sales'].max():,.2f}")
        k4.metric("Lowest Predicted Sale", f"${filtered_fc['Predicted_Weekly_Sales'].min():,.2f}")

        st.download_button(
            label="Download Filtered Forecasts (CSV)",
            data=export_dataframe_csv(filtered_fc),
            file_name="filtered_sales_forecasts.csv",
            mime="text/csv",
        )

        col_hi, col_lo = st.columns(2)
        with col_hi:
            st.markdown("**Highest Predicted Sales (Top 10)**")
            st.dataframe(
                filtered_fc.sort_values("Predicted_Weekly_Sales", ascending=False).head(10),
                use_container_width=True,
                hide_index=True,
            )
        with col_lo:
            st.markdown("**Lowest Predicted Sales (Bottom 10)**")
            st.dataframe(
                filtered_fc.sort_values("Predicted_Weekly_Sales", ascending=True).head(10),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("**Filtered Forecast Table (First 1,000 rows shown)**")
        st.dataframe(filtered_fc.head(1000), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5 – MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif selected_page == "Model Performance":
    st.subheader("Model Performance & Chronological Validation")

    st.markdown("**Model Comparison Results (`outputs/model_comparison.csv`)**")
    st.dataframe(
        model_comparison.style.format({"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "R2": "{:.4f}", "WMAE": "{:,.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    best_row = model_comparison.loc[model_comparison["WMAE"].idxmin()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Model", str(best_row["Model"]))
    m2.metric("WMAE", f"{best_row['WMAE']:,.2f}")
    m3.metric("MAE", f"{best_row['MAE']:,.2f}")
    m4.metric("R-squared (R²)", f"{best_row['R2']:.4f}")

    metric_choice = st.selectbox("Select Metric for Comparison Chart", ["WMAE", "MAE", "RMSE", "R2"])
    st.plotly_chart(plot_model_comparison(model_comparison, metric=metric_choice), use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_actual_vs_predicted(validation_preds), use_container_width=True)
    with c_right:
        st.plotly_chart(plot_error_distribution(validation_preds), use_container_width=True)

    with st.expander("Why Chronological Validation Matters in Time Series Forecasting", expanded=True):
        st.markdown(
            """
            - **Prevents Data Leakage:** Random train/test splitting leaks future seasonal patterns, promotions, and
              macroeconomic states into the training set, artificially inflating accuracy.
            - **Mirrors Production Deployment:** In retail forecasting, only historical weeks are known when predicting
              upcoming weeks. Holding out the final 12 chronological weeks (`2012-08-10` onward) evaluates true
              forward-looking generalization.
            - **Holiday-Weighted Evaluation (WMAE):** Walmart's Weighted Mean Absolute Error assigns a 5x weight to
              holiday weeks compared to 1x for non-holiday weeks, prioritizing accuracy during peak retail events.
            """
        )


# ---------------------------------------------------------------------------
# PAGE 6 – BUSINESS INSIGHTS
# ---------------------------------------------------------------------------
elif selected_page == "Business Insights":
    st.subheader("Data-Driven Business Insights")
    st.caption("All insights below are computed directly from actual project outputs.")

    top_stores = store_summary.sort_values("Total_Sales", ascending=False)
    bottom_stores = store_summary.sort_values("Total_Sales", ascending=True)
    top_depts = dept_summary.sort_values("Total_Sales", ascending=False)
    monthly_df = compute_monthly_sales(historical_weekly)
    peak_month = monthly_df.loc[monthly_df["Total_Sales"].idxmax()]
    low_month = monthly_df.loc[monthly_df["Total_Sales"].idxmin()]

    val_hol = validation_preds.groupby(validation_preds["IsHoliday"].astype(bool))["Actual_Sales"].mean()
    fc_hol = forecast_results.groupby(forecast_results["IsHoliday"].astype(bool))["Predicted_Weekly_Sales"].mean()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Top-Performing Stores")
        top5_store_share = top_stores.head(5)["Total_Sales"].sum() / top_stores["Total_Sales"].sum() * 100
        st.write(
            f"- **Top 5 Stores** ({', '.join('Store ' + str(s) for s in top_stores.head(5)['Store'])}) account for "
            f"**{top5_store_share:.1f}%** of total historical sales."
        )
        st.write(
            f"- **#1 Store:** Store {int(top_stores.iloc[0]['Store'])} with "
            f"{format_currency(float(top_stores.iloc[0]['Total_Sales']))} total sales "
            f"(avg ${top_stores.iloc[0]['Average_Sales']:,.2f}/record)."
        )
        st.dataframe(top_stores.head(5), use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### Top-Performing Departments")
        top5_dept_share = top_depts.head(5)["Total_Sales"].sum() / top_depts["Total_Sales"].sum() * 100
        st.write(
            f"- **Top 5 Departments** ({', '.join('Dept ' + str(d) for d in top_depts.head(5)['Dept'])}) generate "
            f"**{top5_dept_share:.1f}%** of total historical sales."
        )
        st.write(
            f"- **#1 Department:** Dept {int(top_depts.iloc[0]['Dept'])} with "
            f"{format_currency(float(top_depts.iloc[0]['Total_Sales']))} total sales."
        )
        st.dataframe(top_depts.head(5), use_container_width=True, hide_index=True)

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("### Historical Seasonality & Holiday Impact")
        st.write(
            f"- **Peak Historical Month:** {peak_month['Month_Name']} "
            f"({format_currency(float(peak_month['Total_Sales']))} total; "
            f"{format_currency(float(peak_month['Average_Weekly_Sales']))}/week avg)."
        )
        st.write(
            f"- **Lowest Historical Month:** {low_month['Month_Name']} "
            f"({format_currency(float(low_month['Total_Sales']))} total)."
        )
        if True in val_hol.index and False in val_hol.index:
            lift = (val_hol[True] - val_hol[False]) / val_hol[False] * 100
            st.write(
                f"- **Validation Holiday Comparison:** Holiday avg `${val_hol[True]:,.2f}` vs. "
                f"Non-Holiday avg `${val_hol[False]:,.2f}` ({lift:+.1f}%)."
            )

    with col4:
        st.markdown("### Future Forecast Outlook")
        top_fc_store = forecast_results.groupby("Store")["Predicted_Weekly_Sales"].sum().idxmax()
        top_fc_dept = forecast_results.groupby("Dept")["Predicted_Weekly_Sales"].sum().idxmax()
        st.write(
            f"- **Total Predicted Sales:** {format_currency(float(forecast_results['Predicted_Weekly_Sales'].sum()))} "
            f"across {len(forecast_results):,} future store-department-week records."
        )
        st.write(f"- **Top Forecasted Store:** Store {int(top_fc_store)} | **Top Forecasted Dept:** Dept {int(top_fc_dept)}")
        if True in fc_hol.index and False in fc_hol.index:
            fc_lift = (fc_hol[True] - fc_hol[False]) / fc_hol[False] * 100
            st.write(
                f"- **Forecast Holiday Comparison:** Holiday avg `${fc_hol[True]:,.2f}` vs. "
                f"Non-Holiday avg `${fc_hol[False]:,.2f}` ({fc_lift:+.1f}%)."
            )

    st.divider()
    st.markdown("### Store & Department Opportunities")
    st.write(
        f"- **Store-Level Opportunity:** Lower-volume stores such as Store {int(bottom_stores.iloc[0]['Store'])} "
        f"({format_currency(float(bottom_stores.iloc[0]['Total_Sales']))} total) and Store "
        f"{int(bottom_stores.iloc[1]['Store'])} ({format_currency(float(bottom_stores.iloc[1]['Total_Sales']))} total) "
        "may benefit from targeted promotional markdowns and assortment optimization modeled on top-performing stores."
    )
    st.write(
        "- **Department-Level Opportunity:** Prioritize inventory buffers and staffing in top-revenue departments "
        f"(especially Dept {int(top_depts.iloc[0]['Dept'])} and Dept {int(top_depts.iloc[1]['Dept'])}) ahead of "
        f"peak seasonal months ({peak_month['Month_Name']}) and holiday weeks."
    )


# ---------------------------------------------------------------------------
# PAGE 7 – ABOUT PROJECT
# ---------------------------------------------------------------------------
elif selected_page == "About Project":
    st.subheader("About the Project")
    st.markdown(
        """
        ### Project Overview
        **Sales Forecasting and Business Intelligence using Machine Learning** transforms an end-to-end Walmart
        Store Sales Forecasting workflow into an interactive retail analytics and prediction application.

        ### Business Problem & Objectives
        Retailers manage thousands of store-department combinations with strong seasonal and holiday demand swings.
        Accurate weekly sales forecasts help optimize inventory allocation, staffing, and promotional markdowns.
        - Analyze historical weekly sales across 45 Walmart stores and 81 departments.
        - Build and compare machine learning models using chronological validation and Walmart's WMAE metric.
        - Deliver interactive historical analytics, store-department forecasts, batch export, and executive insights.

        ### Dataset & Preprocessing
        - **Source:** Walmart Recruiting – Store Sales Forecasting (Kaggle).
        - **Tables:** `train.csv` (421,570 rows), `test.csv` (115,064 rows), `features.csv`, and `stores.csv`.
        - **Cleaning:** Parsed `Date` columns, left-merged store metadata and macroeconomic/markdown features on
          `Store` and `Date`, and filled missing `MarkDown1`–`MarkDown5` values with `0`.

        ### Feature Engineering
        Extracted calendar features (`Year`, `Month`, `Week`, `Quarter`, `Day`, `DayOfWeek`) alongside store,
        department, holiday, store type/size, markdowns, temperature, fuel price, CPI, and unemployment
        (20 total features).

        ### Machine Learning & Evaluation
        - **Models Evaluated:** `RandomForestRegressor` and `HistGradientBoostingRegressor` inside `scikit-learn`
          `Pipeline` + `ColumnTransformer` (median imputation for numeric features, most-frequent + `OrdinalEncoder`
          for categoricals).
        - **Validation:** Chronological holdout of the final 12 historical weeks (`2012-08-10` onward).
        - **Metrics:** MAE, RMSE, R², and Weighted MAE (5x weight on holiday weeks).
        - **Selected Model:** `{best_model}` (saved in `artifacts/sales_forecasting_model.pkl`).

        ### Technology Stack
        Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit, Plotly, Matplotlib, Seaborn.

        ### Limitations & Future Improvements
        - **Limitations:** Forecasts rely on available future feature values in `test.csv` and do not incorporate
          post-2013 external economic shocks or lag-based autoregressive features across multi-week horizons.
        - **Future Improvements:** Add lag/rolling-window features with recursive multi-step forecasting,
          hyperparameter tuning, prediction intervals, and automated retraining pipelines.
        """.format(best_model=best_model_name)
    )
