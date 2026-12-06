
import pandas as pd
import numpy as np
import time

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Start timer
start_time = time.time()

# Load dataset
df = pd.read_csv("data/hour.csv")
df["dteday"] = pd.to_datetime(df["dteday"])

df["timestamp"] = (
    df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("timestamp").set_index("timestamp")

# Define final test period
test_start = pd.Timestamp("2012-12-04")
test_end = pd.Timestamp("2013-01-01")

# Create continuous hourly timeline
full_index = pd.date_range(
    start=df.index.min(),
    end=test_end - pd.Timedelta(hours=1),
    freq="h"
)

# Missing hours remain NaN
hourly_demand = df["cnt"].reindex(full_index)

# Use the previous 90 days for initial SARIMA training
train_start = test_start - pd.Timedelta(days=90)

train_series = hourly_demand[
    (hourly_demand.index >= train_start) &
    (hourly_demand.index < test_start)
]

print("SARIMA training hours:", len(train_series))

# Fit SARIMA model
print("\nTraining SARIMA model...")

model = SARIMAX(
    train_series,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 24),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(
    disp=False,
    maxiter=100
)

print("SARIMA training completed!")

# Rolling 24-hour forecasts
all_predictions = []

for day in pd.date_range(
    start=test_start,
    end=test_end - pd.Timedelta(days=1),
    freq="D"
):

    # Forecast the next 24 hours
    forecast = fitted_model.get_forecast(
        steps=24
    ).predicted_mean

    day_index = pd.date_range(
        start=day,
        periods=24,
        freq="h"
    )

    # Store predictions
    for timestamp, prediction in zip(
        day_index, forecast
    ):
        all_predictions.append({
            "timestamp": timestamp,
            "sarima_prediction": max(0, prediction)
        })

    # Update model history only after the day has passed
    actual_day = hourly_demand.reindex(day_index)

    fitted_model = fitted_model.append(
        actual_day,
        refit=False
    )

# Create prediction dataframe
predictions = pd.DataFrame(all_predictions)
predictions = predictions.set_index("timestamp")

# Add actual values and baseline
predictions["actual_cnt"] = hourly_demand.reindex(
    predictions.index
)

predictions["baseline_prediction"] = hourly_demand.reindex(
    predictions.index - pd.Timedelta(hours=168)
).to_numpy()

# Evaluate only hours with actual values
evaluation = predictions.dropna(
    subset=[
        "actual_cnt",
        "sarima_prediction",
        "baseline_prediction"
    ]
)

actual = evaluation["actual_cnt"]

sarima_mae = mean_absolute_error(
    actual, evaluation["sarima_prediction"]
)

sarima_rmse = np.sqrt(mean_squared_error(
    actual, evaluation["sarima_prediction"]
))

baseline_mae = mean_absolute_error(
    actual, evaluation["baseline_prediction"]
)

baseline_rmse = np.sqrt(mean_squared_error(
    actual, evaluation["baseline_prediction"]
))

# Compare with Gradient Boosting on common hours
gb = pd.read_csv(
    "reports/final_test_predictions.csv",
    index_col=0,
    parse_dates=True
)

comparison = evaluation.join(
    gb[["gb_prediction"]],
    how="inner"
).dropna()

gb_mae = mean_absolute_error(
    comparison["actual_cnt"],
    comparison["gb_prediction"]
)

gb_rmse = np.sqrt(mean_squared_error(
    comparison["actual_cnt"],
    comparison["gb_prediction"]
))

# Calculate metrics on exactly the same hours
actual_common = comparison["actual_cnt"]

sarima_mae = mean_absolute_error(
    actual_common, comparison["sarima_prediction"]
)

sarima_rmse = np.sqrt(mean_squared_error(
    actual_common, comparison["sarima_prediction"]
))

baseline_mae = mean_absolute_error(
    actual_common, comparison["baseline_prediction"]
)

baseline_rmse = np.sqrt(mean_squared_error(
    actual_common, comparison["baseline_prediction"]
))

# Save SARIMA predictions
predictions.to_csv(
    "reports/sarima_predictions.csv"
)

# Model comparison table
metrics = pd.DataFrame([
    {
        "Model": "Same-hour-last-week",
        "MAE": round(baseline_mae, 2),
        "RMSE": round(baseline_rmse, 2)
    },
    {
        "Model": "Gradient Boosting",
        "MAE": round(gb_mae, 2),
        "RMSE": round(gb_rmse, 2)
    },
    {
        "Model": "SARIMA",
        "MAE": round(sarima_mae, 2),
        "RMSE": round(sarima_rmse, 2)
    }
])

metrics.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# Display results
print("\nFINAL MODEL COMPARISON")
print("------------------------------")
print(metrics.to_string(index=False))

print("\nCommon evaluation hours:", len(comparison))
print("SARIMA runtime:", round(time.time() - start_time, 2), "seconds")

print("\nFiles saved successfully!")
