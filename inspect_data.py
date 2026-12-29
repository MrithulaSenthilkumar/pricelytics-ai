import pandas as pd
import os

# Dataset folder
folder = "data/raw"

# List all CSV files
files = os.listdir(folder)

print("PRICELYTICS AI")
print("DATASET INSPECTION")
print("=" * 50)

for file in files:

    if file.endswith(".csv"):

        path = os.path.join(folder, file)

        print("\nDataset:", file)

        # Read only first 5 rows
        df = pd.read_csv(path, nrows=5)

        # Display column names
        print("\nColumns:")
        print(df.columns.tolist())

        # Display first 5 records
        print("\nSample Data:")
        print(df.head())

        print("-" * 50)