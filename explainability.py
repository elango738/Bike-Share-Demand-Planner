
import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import GradientBoostingRegressor
from pathlib import Path

# --------------------------------
# 1. Project paths and settings
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "hour.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

TEST_START = pd.Timestamp("2012-12-04")

FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "lag_24",
    "lag_168"
]

# Same settings selected during validation
MODEL_SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "max_depth": 4,
    "random_state": 42
}


# --------------------------------
# 2. Load and prepare data
# --------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

df["datetime"] = (
    pd.to_datetime(df["dteday"]) +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime")
df = df.set_index("datetime")

# Create a complete hourly timeline.
# Missing hours remain missing; they are not filled with actual demand.
hourly = df[["cnt"]].reindex(
    pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq="h"
    )
)

# Calendar information is known in advance.
calendar = df[
    [
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday"
    ]
].copy()

calendar = calendar.reindex(hourly.index)

# Use exact timestamps for past-demand features.
# This avoids incorrect lags when some hours are missing.
features = calendar.copy()

features["lag_24"] = hourly["cnt"].reindex(
    hourly.index - pd.Timedelta(hours=24)
).to_numpy()

features["lag_168"] = hourly["cnt"].reindex(
    hourly.index - pd.Timedelta(hours=168)
).to_numpy()

features["target"] = hourly["cnt"]

# Only rows with known target and required past-demand inputs.
model_data = features.dropna(
    subset=FEATURES + ["target"]
).copy()

train_data = model_data[model_data.index < TEST_START].copy()
test_data = model_data[model_data.index >= TEST_START].copy()

X_train = train_data[FEATURES]
y_train = train_data["target"]

X_test = test_data[FEATURES]
y_test = test_data["target"]

print("Training rows:", len(X_train))
print("Test rows available for explanation:", len(X_test))


# --------------------------------
# 3. Train Gradient Boosting model
# --------------------------------

print("\nTraining Gradient Boosting model...")

model = GradientBoostingRegressor(**MODEL_SETTINGS)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model training completed.")


# --------------------------------
# 4. Calculate SHAP explanations
# --------------------------------

print("\nCalculating SHAP explanations...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

shap_values = np.asarray(shap_values)

# Make sure the output has the expected shape.
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 0]

shap_df = pd.DataFrame(
    shap_values,
    columns=FEATURES,
    index=X_test.index
)

print("SHAP explanations calculated.")


# --------------------------------
# 5. Convert technical features
#    into simple explanations
# --------------------------------

FEATURE_NAMES = {
    "lag_24": "Demand at the same hour yesterday",
    "lag_168": "Demand at the same hour last week",
    "hr": "Time of day",
    "weekday": "Day of the week",
    "workingday": "Working-day pattern",
    "holiday": "Holiday status",
    "season": "Seasonal pattern",
    "mnth": "Month of the year",
    "yr": "Yearly demand pattern"
}


def explain_feature(feature, contribution):
    """Create a plain-language explanation."""

    name = FEATURE_NAMES.get(feature, feature)

    if contribution > 0:
        direction = "increased"
    else:
        direction = "reduced"

    amount = abs(contribution)

    return (
        f"{name} {direction} the forecast "
        f"by approximately {amount:.1f} rentals."
    )


# --------------------------------
# 6. Day-level explanations
# --------------------------------

print("\nCreating daily explanations...")

daily_explanations = []
peak_explanations = []

for day, day_data in X_test.groupby(X_test.index.date):

    day_index = day_data.index
    day_predictions = pd.Series(
        model.predict(day_data),
        index=day_index
    )

    day_shap = shap_df.loc[day_index]

    # Total predicted demand for this day.
    predicted_total = day_predictions.sum()

    # Sum each feature's SHAP contributions over the day.
    daily_contribution = day_shap.sum().sort_values(
        key=lambda values: values.abs(),
        ascending=False
    )

    top_reasons = []

    for feature, contribution in daily_contribution.head(3).items():
        top_reasons.append(
            explain_feature(feature, contribution)
        )

    # Compare with the previous four available same weekdays.
    historical = hourly.loc[
        hourly.index < pd.Timestamp(day)
    ]

    same_weekday = historical[
        historical.index.dayofweek == pd.Timestamp(day).dayofweek
    ]

    previous_days = same_weekday.groupby(
        same_weekday.index.date
    )["cnt"].sum().tail(4)

    if len(previous_days) > 0:
        typical_total = previous_days.mean()
        difference = predicted_total - typical_total
    else:
        typical_total = np.nan
        difference = np.nan

    # Reliability warning based on known calendar information.
    first_row = day_data.iloc[0]

    warnings = []

    if first_row["holiday"] == 1:
        warnings.append(
            "Holiday: demand may differ from a normal day."
        )

    if first_row["workingday"] == 0 and first_row["holiday"] == 0:
        warnings.append(
            "Non-working day: weekend demand patterns may differ."
        )

    if not warnings:
        reliability = "No special calendar warning detected."
    else:
        reliability = " ".join(warnings) + (
            " Treat this forecast with extra caution."
        )

    daily_explanations.append({
        "date": str(day),
        "predicted_daily_demand": round(predicted_total, 1),
        "recent_comparable_day_average": (
            round(typical_total, 1)
            if pd.notna(typical_total) else np.nan
        ),
        "difference_from_comparable_days": (
            round(difference, 1)
            if pd.notna(difference) else np.nan
        ),
        "reason_1": top_reasons[0] if len(top_reasons) > 0 else "",
        "reason_2": top_reasons[1] if len(top_reasons) > 1 else "",
        "reason_3": top_reasons[2] if len(top_reasons) > 2 else "",
        "reliability_note": reliability
    })

    # --------------------------------
    # 7. Top three peak hours
    # --------------------------------

    top_hours = day_predictions.nlargest(3)

    for timestamp, prediction in top_hours.items():

        hour_reasons = day_shap.loc[timestamp].sort_values(
            key=lambda values: values.abs(),
            ascending=False
        )

        main_feature = hour_reasons.index[0]
        main_contribution = hour_reasons.iloc[0]

        peak_explanations.append({
            "date": str(day),
            "hour": timestamp.strftime("%H:%M"),
            "predicted_rentals": round(prediction, 1),
            "main_reason": explain_feature(
                main_feature,
                main_contribution
            )
        })


# --------------------------------
# 8. Save explanation reports
# --------------------------------

daily_df = pd.DataFrame(daily_explanations)
peaks_df = pd.DataFrame(peak_explanations)

daily_path = REPORT_DIR / "daily_explanations.csv"
peaks_path = REPORT_DIR / "peak_hour_explanations.csv"

daily_df.to_csv(daily_path, index=False)
peaks_df.to_csv(peaks_path, index=False)

print("\nDaily explanations saved:", daily_path)
print("Peak-hour explanations saved:", peaks_path)


# --------------------------------
# 9. Validate one explanation
# --------------------------------

print("\nValidating explanation with a what-if test...")

# Find the test hour where last week's demand
# has the strongest SHAP contribution.
selected_index = shap_df["lag_168"].abs().idxmax()

original_row = X_test.loc[[selected_index]].copy()

original_prediction = model.predict(original_row)[0]

# What-if experiment: increase last week's demand
# by 50 rentals. This is a hypothetical input change.
changed_row = original_row.copy()
changed_row.loc[:, "lag_168"] += 50

changed_prediction = model.predict(changed_row)[0]

forecast_change = changed_prediction - original_prediction

validation_result = pd.DataFrame([{
    "date_time": str(selected_index),
    "original_lag_168": float(original_row["lag_168"].iloc[0]),
    "changed_lag_168": float(changed_row["lag_168"].iloc[0]),
    "original_prediction": round(original_prediction, 2),
    "prediction_after_change": round(changed_prediction, 2),
    "forecast_change": round(forecast_change, 2)
}])

validation_path = REPORT_DIR / "explanation_validation.csv"
validation_result.to_csv(validation_path, index=False)

print(validation_result.to_string(index=False))


# --------------------------------
# 10. Display sample explanations
# --------------------------------

print("\n========== SAMPLE DAILY EXPLANATION ==========")

if not daily_df.empty:
    print(daily_df.iloc[0].to_string())

print("\n========== SAMPLE PEAK-HOUR EXPLANATIONS ==========")

if not peaks_df.empty:
    first_date = peaks_df["date"].iloc[0]
    print(
        peaks_df[peaks_df["date"] == first_date].to_string(index=False)
    )

print("\n========== COMPLETED ==========")
print("All explanation reports have been generated.")
