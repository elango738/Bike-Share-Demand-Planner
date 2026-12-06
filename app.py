
import os
import pandas as pd
import streamlit as st

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Bike Share Demand Planner",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 Bike Share Demand Planner")
st.subheader("Hourly Bike Rental Forecasting with Explainable AI")

st.markdown(
    "A forecasting dashboard to help bike-share operators "
    "understand demand and plan bicycle availability."
)

REPORTS_FOLDER = "reports"


# =========================================================
# 2. LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    predictions = pd.read_csv(
        os.path.join(REPORTS_FOLDER, "final_test_predictions.csv")
    )

    comparison = pd.read_csv(
        os.path.join(REPORTS_FOLDER, "model_comparison.csv")
    )

    daily = pd.read_csv(
        os.path.join(REPORTS_FOLDER, "daily_explanations.csv")
    )

    peaks = pd.read_csv(
        os.path.join(REPORTS_FOLDER, "peak_hour_explanations.csv")
    )

    sarima = pd.read_csv(
        os.path.join(REPORTS_FOLDER, "sarima_predictions.csv")
    )

    # Convert date columns
    predictions["timestamp"] = pd.to_datetime(
        predictions["timestamp"]
    )

    sarima["timestamp"] = pd.to_datetime(
        sarima["timestamp"]
    )

    daily["date"] = pd.to_datetime(
        daily["date"]
    ).dt.date

    peaks["date"] = pd.to_datetime(
        peaks["date"]
    ).dt.date

    # Add SARIMA predictions to the main predictions table
    predictions = predictions.merge(
        sarima[["timestamp", "sarima_prediction"]],
        on="timestamp",
        how="left"
    )

    return predictions, comparison, daily, peaks


try:

    predictions, comparison, daily, peaks = load_data()

except FileNotFoundError as error:

    st.error("A required CSV file is missing.")
    st.write(str(error))

    st.info(
        "Check that all five CSV files are available "
        "inside the reports folder."
    )

    st.stop()

except Exception as error:

    st.error("Unable to load project data.")
    st.write(str(error))
    st.stop()


# =========================================================
# 3. CHECK REQUIRED COLUMNS
# =========================================================

required_columns = [
    "timestamp",
    "actual_cnt",
    "baseline_prediction",
    "gb_prediction",
    "sarima_prediction"
]

for column in required_columns:

    if column not in predictions.columns:

        st.error(
            f"Required column is missing: {column}"
        )

        st.stop()


# =========================================================
# 4. SIDEBAR SETTINGS
# =========================================================

st.sidebar.title("⚙️ Forecast Settings")

model_name = st.sidebar.selectbox(
    "Choose Forecast Model",
    [
        "Same-hour-last-week (Baseline)",
        "Gradient Boosting",
        "SARIMA"
    ]
)

available_dates = sorted(
    predictions["timestamp"].dt.date.unique()
)

if len(available_dates) == 0:

    st.error("No forecast dates are available.")
    st.stop()

selected_date = st.sidebar.date_input(
    "Select Forecast Date",
    value=available_dates[0],
    min_value=available_dates[0],
    max_value=available_dates[-1]
)


# =========================================================
# 5. SELECT MODEL
# =========================================================

if model_name == "Same-hour-last-week (Baseline)":

    prediction_column = "baseline_prediction"
    selected_model_name = "Baseline"

elif model_name == "Gradient Boosting":

    prediction_column = "gb_prediction"
    selected_model_name = "Gradient Boosting"

else:

    prediction_column = "sarima_prediction"
    selected_model_name = "SARIMA"


# =========================================================
# 6. FILTER SELECTED DATE
# =========================================================

day_data = predictions[
    predictions["timestamp"].dt.date == selected_date
].copy()

if day_data.empty:

    st.warning("No predictions available for this date.")
    st.stop()

day_data = day_data.sort_values(
    "timestamp"
)

predicted_total = day_data[
    prediction_column
].sum()

actual_total = day_data[
    "actual_cnt"
].sum(min_count=1)


# =========================================================
# 7. FORECAST SUMMARY
# =========================================================

st.divider()

st.header(f"📅 Forecast Summary - {selected_date}")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Predicted Daily Rentals",
    f"{predicted_total:,.0f}"
)

if pd.notna(actual_total):

    col2.metric(
        "Actual Daily Rentals",
        f"{actual_total:,.0f}"
    )

else:

    col2.metric(
        "Actual Daily Rentals",
        "Not Available"
    )

col3.metric(
    "Selected Model",
    selected_model_name
)


# =========================================================
# 8. HOURLY FORECAST CHART
# =========================================================

st.divider()

st.header("📊 24-Hour Demand Forecast")

chart_data = day_data.set_index(
    "timestamp"
)[
    [prediction_column, "actual_cnt"]
].rename(
    columns={
        prediction_column: "Predicted Rentals",
        "actual_cnt": "Actual Rentals"
    }
)

st.line_chart(
    chart_data,
    height=400
)

st.caption(
    "The chart compares hourly predicted rentals with actual rentals. "
    "Missing actual observations are displayed as gaps."
)


# =========================================================
# 9. MODEL PERFORMANCE COMPARISON
# =========================================================

st.divider()

st.header("🏆 Model Performance Comparison")

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

if "Model" in comparison.columns:

    if selected_model_name == "Baseline":

        matching_metrics = comparison[
            comparison["Model"].str.contains(
                "baseline",
                case=False,
                na=False
            )
        ]

    elif selected_model_name == "Gradient Boosting":

        matching_metrics = comparison[
            comparison["Model"].str.contains(
                "gradient",
                case=False,
                na=False
            )
        ]

    else:

        matching_metrics = comparison[
            comparison["Model"].str.contains(
                "sarima",
                case=False,
                na=False
            )
        ]

    if not matching_metrics.empty:

        metric_row = matching_metrics.iloc[0]

        metric_col1, metric_col2 = st.columns(2)

        metric_col1.metric(
            "MAE",
            f"{float(metric_row['MAE']):.2f}"
        )

        metric_col2.metric(
            "RMSE",
            f"{float(metric_row['RMSE']):.2f}"
        )

st.caption(
    "Lower MAE and RMSE indicate better forecast accuracy. "
    "All three models were compared on the same test observations."
)


# =========================================================
# 10. TOP THREE PEAK DEMAND HOURS
# =========================================================

st.divider()

st.header("🔥 Top 3 Peak Demand Hours")

top_hours = day_data.nlargest(
    3,
    prediction_column
)

if model_name == "Gradient Boosting":

    daily_peaks = peaks[
        peaks["date"] == selected_date
    ].copy()

    if not daily_peaks.empty:

        daily_peaks = daily_peaks.sort_values(
            "predicted_rentals",
            ascending=False
        ).head(3)

        for _, peak in daily_peaks.iterrows():

            peak_time = str(peak["hour"])

            st.write(
                f"**{peak_time}** — "
                f"{float(peak['predicted_rentals']):,.0f} rentals"
            )

            st.caption(
                str(peak["main_reason"])
            )

    else:

        st.info(
            "Peak-hour explanations are not available for this date."
        )

else:

    for _, peak in top_hours.iterrows():

        peak_time = peak["timestamp"].strftime("%H:%M")

        st.write(
            f"**{peak_time}** — "
            f"{float(peak[prediction_column]):,.0f} predicted rentals"
        )

        if model_name == "SARIMA":

            st.caption(
                "Forecast generated using historical time-series "
                "patterns and seasonality."
            )

        else:

            st.caption(
                "Forecast is based on the same hour from the previous week."
            )


# =========================================================
# 11. EXPLAINABLE AI
# =========================================================

st.divider()

st.header("🧠 Why Does the Model Predict This Demand?")

if model_name == "Gradient Boosting":

    explanation = daily[
        daily["date"] == selected_date
    ]

    if explanation.empty:

        st.info(
            "Daily explanation is not available for this date."
        )

    else:

        exp = explanation.iloc[0]

        st.write(
            f"The model predicts approximately "
            f"**{float(exp['predicted_daily_demand']):,.0f} rentals** "
            f"for this day."
        )

        difference = float(
            exp["difference_from_comparable_days"]
        )

        if difference >= 0:

            st.write(
                f"Predicted demand is approximately "
                f"**{difference:,.0f} rentals higher** "
                f"than recent comparable days."
            )

        else:

            st.write(
                f"Predicted demand is approximately "
                f"**{abs(difference):,.0f} rentals lower** "
                f"than recent comparable days."
            )

        st.markdown(
            "**Main factors influencing the forecast:**"
        )

        st.write(
            "1. " + str(exp["reason_1"])
        )

        st.write(
            "2. " + str(exp["reason_2"])
        )

        st.write(
            "3. " + str(exp["reason_3"])
        )

        st.info(
            "Reliability: " + str(exp["reliability_note"])
        )


elif model_name == "SARIMA":

    st.write(
        f"SARIMA predicts approximately "
        f"**{predicted_total:,.0f} rentals** "
        f"for the selected day."
    )

    st.info(
        "SARIMA uses historical rental observations and "
        "time-series patterns to generate hourly forecasts."
    )

    st.caption(
        "This model does not use SHAP explanations. "
        "Its predictions are based on the fitted time-series model."
    )


else:

    st.write(
        "The baseline model follows a simple forecasting rule."
    )

    st.info(
        "Each hourly prediction is copied from the same hour "
        "exactly seven days earlier."
    )

    st.write(
        f"Total predicted demand for this day: "
        f"**{predicted_total:,.0f} rentals**."
    )

    st.caption(
        "The baseline explanation is the previous week's "
        "matching hourly demand."
    )


# =========================================================
# 12. OPERATOR RECOMMENDATION
# =========================================================

st.divider()

st.header("📌 Operator Recommendation")

if not top_hours.empty:

    recommended_times = []

    for _, row in top_hours.iterrows():

        recommended_times.append(
            row["timestamp"].strftime("%H:%M")
        )

    st.success(
        "Prepare sufficient bicycles before the expected peak hours: "
        + ", ".join(recommended_times)
        + ". Monitor demand and reposition bicycles according "
        "to actual station-level availability."
    )


# =========================================================
# 13. ASSUMPTIONS AND LIMITATIONS
# =========================================================

with st.expander(
    "ℹ️ Forecast Assumptions and Limitations"
):

    st.markdown(
        """
        **Forecast assumptions**

        1. Forecasts cover the final 28 days of the dataset.
        2. The baseline uses demand from the same hour in the previous week.
        3. Gradient Boosting uses calendar information and historical demand.
        4. SARIMA uses historical time-series patterns.

        **Data leakage prevention**

        5. Actual future-day weather is not used because it is unavailable
           at forecast time.
        6. Historical rental demand is used only from earlier timestamps.
        7. The target columns casual and registered are excluded as
           predictors because their sum equals total rentals.

        **Limitations**

        8. Two actual hourly observations are missing in the final test period.
        9. Predictions represent total hourly rentals, not station-specific demand.
        10. Forecasts support operational planning but do not guarantee actual demand.
        """
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "Bike Share Demand Planner | RAP Internship Assignment"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn, SHAP and Streamlit."
)
