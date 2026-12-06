
import pandas as pd

# Load dataset
df = pd.read_csv("data/hour.csv")

# Convert date and create timestamp
df["dteday"] = pd.to_datetime(df["dteday"])

df["timestamp"] = (
    df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
)

# Sort chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# Define test period
test_start = pd.Timestamp("2012-12-04 00:00:00")
test_end = pd.Timestamp("2012-12-31 23:00:00")

# Training data: everything before test period
train_data = df[df["timestamp"] < test_start].copy()

# Create complete 28-day test timeline
test_timeline = pd.date_range(
    start=test_start,
    end=test_end,
    freq="h"
)

test_grid = pd.DataFrame({
    "timestamp": test_timeline
})

# Add available actual rental counts
actual_data = df[["timestamp", "cnt"]].rename(
    columns={"cnt": "actual_cnt"}
)

test_grid = test_grid.merge(
    actual_data,
    on="timestamp",
    how="left"
)

# Display split information
print("TRAINING PERIOD")
print("Start:", train_data["timestamp"].min())
print("End:", train_data["timestamp"].max())
print("Training records:", len(train_data))

print("\nTESTING PERIOD")
print("Start:", test_grid["timestamp"].min())
print("End:", test_grid["timestamp"].max())
print("Expected test hours:", len(test_grid))

print("\nAVAILABLE ACTUAL VALUES:",
      test_grid["actual_cnt"].notna().sum())

print("MISSING ACTUAL VALUES:",
      test_grid["actual_cnt"].isna().sum())

# Save split files
train_data.to_csv("data/train_data.csv", index=False)
test_grid.to_csv("data/test_data.csv", index=False)

print("\nTraining and testing files saved successfully!")
