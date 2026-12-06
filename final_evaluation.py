
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/hour.csv")
df["dteday"] = pd.to_datetime(df["dteday"])

# Create exact hourly timestamps
df["timestamp"] = (
    df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("timestamp").set_index("timestamp")

# Final test period
test_start = pd.Timestamp("2012-12-04")
test_end = pd.Timestamp("2013-01-01")

# Create historical lag features using exact timestamps
history = df["cnt"]

df["lag_24"] = history.reindex(
    df.index - pd.Timedelta(hours=24)
).to_numpy()

df["lag_168"] = history.reindex(
    df.index - pd.Timedelta(hours=168)
).to_numpy()

features = [
    "season", "yr", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "lag_24", "lag_168"
]

# Training data: everything before the final test
train = df[df.index < test_start].dropna(
    subset=features + ["cnt"]
)

# Final test data
test = df[
    (df.index >= test_start) &
    (df.index < test_end)
].copy()

# Keep only hours where actual and both historical lags exist
evaluation = test.dropna(
    subset=features + ["cnt"]
).copy()

print("Training rows:", len(train))
print("Observed test hours:", test["cnt"].notna().sum())
print("Common evaluation rows:", len(evaluation))

# Train selected Gradient Boosting model
model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=4,
    random_state=42
)

model.fit(train[features], train["cnt"])

# Predictions
evaluation["gb_prediction"] = model.predict(
    evaluation[features]
)

# Baseline: same hour last week
evaluation["baseline_prediction"] = evaluation["lag_168"]

# Calculate metrics
actual = evaluation["cnt"]

gb_mae = mean_absolute_error(
    actual, evaluation["gb_prediction"]
)
gb_rmse = np.sqrt(mean_squared_error(
    actual, evaluation["gb_prediction"]
))

baseline_mae = mean_absolute_error(
    actual, evaluation["baseline_prediction"]
)
baseline_rmse = np.sqrt(mean_squared_error(
    actual, evaluation["baseline_prediction"]
))

print("\nFINAL TEST RESULTS")
print("------------------------------")
print("Gradient Boosting:")
print("MAE:", round(gb_mae, 2))
print("RMSE:", round(gb_rmse, 2))

print("\nSame-hour-last-week Baseline:")
print("MAE:", round(baseline_mae, 2))
print("RMSE:", round(baseline_rmse, 2))

# Save predictions
output = evaluation[
    ["cnt", "gb_prediction", "baseline_prediction"]
].rename(columns={"cnt": "actual_cnt"})

output.to_csv(
    "reports/final_test_predictions.csv"
)

# Save metric comparison
metrics = pd.DataFrame([
    {
        "Model": "Gradient Boosting",
        "MAE": round(gb_mae, 2),
        "RMSE": round(gb_rmse, 2)
    },
    {
        "Model": "Same-hour-last-week Baseline",
        "MAE": round(baseline_mae, 2),
        "RMSE": round(baseline_rmse, 2)
    }
])

metrics.to_csv(
    "reports/final_test_metrics.csv",
    index=False
)

print("\nFinal predictions and metrics saved!")
