
import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------------
# 1. LOAD DATA
# -----------------------------------

df = pd.read_csv("data/hour.csv")
test = pd.read_csv("data/test_data.csv")

df["dteday"] = pd.to_datetime(df["dteday"])

df["timestamp"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("timestamp").reset_index(drop=True)

test["timestamp"] = pd.to_datetime(test["timestamp"])

test_start = pd.Timestamp("2012-12-04 00:00:00")

# -----------------------------------
# 2. CREATE HISTORICAL LAG FEATURES
# -----------------------------------

history = df.set_index("timestamp")["cnt"]

# Exact timestamp lookup avoids errors from missing rows
df["lag_24"] = (
    df["timestamp"] - pd.Timedelta(hours=24)
).map(history)

df["lag_168"] = (
    df["timestamp"] - pd.Timedelta(hours=168)
).map(history)

# -----------------------------------
# 3. SELECT KNOWN FEATURES
# -----------------------------------

features = [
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

# Actual future weather is deliberately excluded.
# casual and registered are also excluded.

# -----------------------------------
# 4. CHRONOLOGICAL TRAINING DATA
# -----------------------------------

train = df[
    (df["timestamp"] < test_start) &
    (df[features].notna().all(axis=1))
].copy()

X_train = train[features]
y_train = train["cnt"]

print("TRAINING RECORDS:", len(train))

# -----------------------------------
# 5. TRAIN GRADIENT BOOSTING MODEL
# -----------------------------------

model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42,
    loss="squared_error"
)

model.fit(X_train, y_train)

# -----------------------------------
# 6. PREPARE TEST FEATURES
# -----------------------------------

test_features = df[
    df["timestamp"].isin(test["timestamp"])
][["timestamp"] + features]

predictions = test.merge(
    test_features,
    on="timestamp",
    how="left"
)

# Predict only when all required features exist
valid_features = predictions[features].notna().all(axis=1)

predictions["gb_prediction"] = np.nan

predictions.loc[valid_features, "gb_prediction"] = (
    model.predict(predictions.loc[valid_features, features])
)

# -----------------------------------
# 7. EVALUATE MODEL
# -----------------------------------

valid = predictions.dropna(
    subset=["actual_cnt", "gb_prediction"]
)

actual = valid["actual_cnt"]
predicted = valid["gb_prediction"]

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

print("\nGRADIENT BOOSTING PERFORMANCE")
print("--------------------------------")
print("Total test hours:", len(predictions))
print("Available predictions:", valid_features.sum())
print("Valid evaluation hours:", len(valid))
print("Unavailable predictions:", (~valid_features).sum())

print("\nMAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# -----------------------------------
# 8. SAVE RESULTS
# -----------------------------------

predictions.to_csv(
    "reports/gradient_boosting_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")
