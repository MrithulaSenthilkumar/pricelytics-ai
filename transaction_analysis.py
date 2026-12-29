import pandas as pd
import os

# Dataset file path
file_path = "data/raw/transaction_data.csv"

print("=" * 60)
print("       PRICELYTICS AI")
print("       TRANSACTION DATA ANALYSIS")
print("=" * 60)

# Check whether the dataset exists
if not os.path.exists(file_path):
    print("ERROR: Dataset file not found!")
    exit()

# Initialize counters
total_records = 0

zero_quantity = 0
negative_quantity = 0
large_quantity = 0

zero_sales = 0
negative_sales = 0

min_quantity = float("inf")
max_quantity = float("-inf")

min_sales = float("inf")
max_sales = float("-inf")

min_discount = float("inf")
max_discount = float("-inf")

# Read CSV in smaller chunks
for chunk in pd.read_csv(file_path, chunksize=100000):

    total_records += len(chunk)

    # Quantity analysis
    zero_quantity += (chunk["QUANTITY"] == 0).sum()

    negative_quantity += (chunk["QUANTITY"] < 0).sum()

    large_quantity += (chunk["QUANTITY"] > 100).sum()

    min_quantity = min(
        min_quantity,
        chunk["QUANTITY"].min()
    )

    max_quantity = max(
        max_quantity,
        chunk["QUANTITY"].max()
    )

    # Sales analysis
    zero_sales += (chunk["SALES_VALUE"] == 0).sum()

    negative_sales += (chunk["SALES_VALUE"] < 0).sum()

    min_sales = min(
        min_sales,
        chunk["SALES_VALUE"].min()
    )

    max_sales = max(
        max_sales,
        chunk["SALES_VALUE"].max()
    )

    # Discount analysis
    min_discount = min(
        min_discount,
        chunk["RETAIL_DISC"].min()
    )

    max_discount = max(
        max_discount,
        chunk["RETAIL_DISC"].max()
    )


# Display final results
print("\n1. TOTAL TRANSACTION RECORDS")
print("Total Records:", total_records)

print("\n2. QUANTITY ANALYSIS")
print("Zero Quantity:", zero_quantity)
print("Negative Quantity:", negative_quantity)
print("Quantity Above 100:", large_quantity)
print("Minimum Quantity:", min_quantity)
print("Maximum Quantity:", max_quantity)

print("\n3. SALES VALUE ANALYSIS")
print("Zero Sales:", zero_sales)
print("Negative Sales:", negative_sales)
print("Minimum Sales:", min_sales)
print("Maximum Sales:", max_sales)

print("\n4. RETAIL DISCOUNT ANALYSIS")
print("Minimum Discount:", min_discount)
print("Maximum Discount:", max_discount)

print("\n" + "=" * 60)
print("       TRANSACTION ANALYSIS COMPLETED")
print("=" * 60)