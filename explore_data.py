
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/hour.csv")

# Convert date into datetime format
df["dteday"] = pd.to_datetime(df["dteday"])

# Create a complete timestamp using date and hour
df["timestamp"] = (
    df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
)

# Sort records chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# 1. Date range
print("START DATE:", df["timestamp"].min())
print("END DATE:", df["timestamp"].max())

# 2. Number of unique days
print("\nTOTAL DAYS:", df["dteday"].nunique())

# 3. Check duplicate timestamps
print("\nDUPLICATE HOURS:", df["timestamp"].duplicated().sum())

# 4. Check missing hourly records
expected_hours = pd.date_range(
    start=df["timestamp"].min(),
    end=df["timestamp"].max(),
    freq="h"
)

missing_hours = expected_hours.difference(df["timestamp"])

print("MISSING HOURLY RECORDS:", len(missing_hours))

# 5. Average rentals by hour
hourly_demand = df.groupby("hr")["cnt"].mean()

plt.figure(figsize=(10, 5))
plt.plot(hourly_demand.index, hourly_demand.values, marker="o")
plt.title("Average Bike Rentals by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Rentals")
plt.xticks(range(24))
plt.grid(True)
plt.tight_layout()
plt.show()



# 6. Investigate missing hourly records

missing_df = pd.DataFrame({
    "timestamp": missing_hours
})

missing_df["date"] = missing_df["timestamp"].dt.date
missing_df["hour"] = missing_df["timestamp"].dt.hour
missing_df["month"] = missing_df["timestamp"].dt.month

print("\nFIRST 30 MISSING TIMESTAMPS")
print(missing_df.head(30))

print("\nMISSING RECORDS BY MONTH")
print(missing_df.groupby("month").size())

print("\nMISSING RECORDS BY HOUR")
print(missing_df.groupby("hour").size())

print("\nDAYS WITH MOST MISSING HOURS")
print(
    missing_df.groupby("date").size()
    .sort_values(ascending=False)
    .head(15)
)





# 7. Check the final 28 days for completeness

all_dates = sorted(df["dteday"].dt.date.unique())

test_dates = all_dates[-28:]

test_data = df[
    df["dteday"].dt.date.isin(test_dates)
]

print("\nTEST PERIOD")
print("Start date:", test_dates[0])
print("End date:", test_dates[-1])

print("\nRECORDS IN FINAL 28 DAYS:", len(test_data))

# Count records per day
daily_counts = test_data.groupby(
    test_data["dteday"].dt.date
).size()

print("\nHOURLY RECORDS PER TEST DAY")
print(daily_counts)

# Identify incomplete days
incomplete_days = daily_counts[daily_counts != 24]

print("\nINCOMPLETE TEST DAYS")
print(incomplete_days)

print("\nNUMBER OF INCOMPLETE TEST DAYS:",
      len(incomplete_days))
