
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load original dataset and test timeline
df = pd.read_csv("data/hour.csv")
test = pd.read_csv("data/test_data.csv")

df["timestamp"] = (
    pd.to_datetime(df["dteday"]) +
    pd.to_timedelta(df["hr"], unit="h")
)

test["timestamp"] = pd.to_datetime(test["timestamp"])

# Create historical rental lookup
history = df.set_index("timestamp")["cnt"]

# Predict using the same hour from the previous week
test["reference_timestamp"] = (
    test["timestamp"] - pd.Timedelta(hours=168)
)

test["baseline_prediction"] = (
    test["reference_timestamp"].map(history)
)

# Evaluate only rows with both actual and predicted values
valid = test.dropna(
    subset=["actual_cnt", "baseline_prediction"]
)

actual = valid["actual_cnt"]
predicted = valid["baseline_prediction"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))

# Display results
print("SAME-HOUR-LAST-WEEK BASELINE")
print("--------------------------------")
print("Total test hours:", len(test))
print("Valid evaluation hours:", len(valid))
print("Unavailable predictions:", test["baseline_prediction"].isna().sum())

print("\nBASELINE PERFORMANCE")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# Save predictions
test.to_csv("reports/baseline_predictions.csv", index=False)

print("\nBaseline predictions saved successfully!")
