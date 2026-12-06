
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/hour.csv")
df["dteday"] = pd.to_datetime(df["dteday"])

df["timestamp"] = (
    df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("timestamp").set_index("timestamp")

# Do not load or use final test-period rows
validation_start = pd.Timestamp("2012-11-06")
test_start = pd.Timestamp("2012-12-04")

df = df[df.index < test_start].copy()

# Create exact timestamp-based historical lags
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

# Training period
train = df[df.index < validation_start].dropna(
    subset=features + ["cnt"]
)

# Validation period
valid = df[df.index >= validation_start].dropna(
    subset=features + ["cnt"]
)

X_train = train[features]
y_train = train["cnt"]

X_valid = valid[features]
y_valid = valid["cnt"]

print("Training rows:", len(train))
print("Validation rows:", len(valid))

configurations = [
    {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
    {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
    {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4}
]

results = []

for i, config in enumerate(configurations, start=1):

    model = GradientBoostingRegressor(
        random_state=42,
        **config
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_valid)

    mae = mean_absolute_error(y_valid, predictions)
    rmse = np.sqrt(mean_squared_error(y_valid, predictions))

    results.append({
        "Configuration": i,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "Settings": str(config)
    })

    print(f"\nConfiguration {i}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

results_df = pd.DataFrame(results)

print("\nVALIDATION RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/validation_tuning_results.csv",
    index=False
)

print("\nCorrected validation results saved!")
