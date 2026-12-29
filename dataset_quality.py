import pandas as pd
import os

# Dataset folder
folder = "data/raw"

print("=" * 60)
print("       PRICELYTICS AI - DATASET QUALITY REPORT")
print("=" * 60)

# Get all CSV files
files = [f for f in os.listdir(folder) if f.endswith(".csv")]

for file in files:

    path = os.path.join(folder, file)

    print("\nDataset:", file)
    print("-" * 60)

    total_rows = 0
    missing_values = {}
    numeric_min = {}
    numeric_max = {}

    # Read large datasets in smaller chunks
    for chunk in pd.read_csv(path, chunksize=100000):

        total_rows += len(chunk)

        # Count missing values
        for column, count in chunk.isnull().sum().items():
            missing_values[column] = (
                missing_values.get(column, 0) + count
            )

        # Numeric column statistics
        numeric_columns = chunk.select_dtypes(
            include="number"
        ).columns

        for column in numeric_columns:

            minimum = chunk[column].min()
            maximum = chunk[column].max()

            if pd.notna(minimum):
                numeric_min[column] = min(
                    numeric_min.get(column, minimum),
                    minimum
                )

            if pd.notna(maximum):
                numeric_max[column] = max(
                    numeric_max.get(column, maximum),
                    maximum
                )

    print("Total Records:", total_rows)

    print("\nMissing Values:")

    for column, count in missing_values.items():
        print(f"{column}: {count}")

    print("\nNumeric Column Ranges:")

    for column in numeric_min:
        print(
            f"{column}: Minimum = {numeric_min[column]}, "
            f"Maximum = {numeric_max[column]}"
        )

    print("\nInspection completed for:", file)

print("\n" + "=" * 60)
print("       DATASET QUALITY INSPECTION COMPLETED")
print("=" * 60)