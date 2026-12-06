
import pandas as pd

# Load the bike-sharing dataset
df = pd.read_csv("data/hour.csv")

# Display first five records
print("\nFIRST FIVE ROWS")
print(df.head())

# Dataset size
print("\nDATASET SHAPE")
print(df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Data types
print("\nDATA TYPES")
print(df.dtypes)

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Basic statistics
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Rental count information
print("\nBIKE RENTAL INFORMATION")
print("Total rentals:", df["cnt"].sum())
print("Average hourly rentals:", round(df["cnt"].mean(), 2))
print("Maximum hourly rentals:", df["cnt"].max())
