import pandas as pd
import os

# --------------------------------------------------
# PRICELYTICS AI - DATA VALIDATION
# --------------------------------------------------

file_path = "data/raw/transaction_data.csv"
output_folder = "data/processed"

os.makedirs(output_folder, exist_ok=True)

report_path = os.path.join(
    output_folder, "validation_report.txt"
)

print("=" * 60)
print("             PRICELYTICS AI")
print("          DATA VALIDATION REPORT")
print("=" * 60)

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "Transaction dataset not found! Check the file path."
    )

# Counters
total_records = 0
zero_quantity = 0
negative_quantity = 0
large_quantity = 0
zero_sales = 0
negative_sales = 0
positive_retail_discount = 0

# Store row hashes to check duplicates across chunks
seen_hashes = set()
duplicate_records = 0

report = []


def display(message=""):
    print(message)
    report.append(str(message))


display("\nLoading transaction data...")

# Read dataset in smaller chunks
for chunk in pd.read_csv(file_path, chunksize=100000):

    total_records += len(chunk)

    # Duplicate analysis
    row_hashes = pd.util.hash_pandas_object(
        chunk, index=False
    )

    duplicate_records += row_hashes.duplicated().sum()
    duplicate_records += row_hashes.isin(seen_hashes).sum()

    seen_hashes.update(row_hashes.unique())

    # Quantity analysis
    zero_quantity += (chunk["QUANTITY"] == 0).sum()
    negative_quantity += (chunk["QUANTITY"] < 0).sum()
    large_quantity += (chunk["QUANTITY"] > 100).sum()

    # Sales analysis
    zero_sales += (chunk["SALES_VALUE"] == 0).sum()
    negative_sales += (chunk["SALES_VALUE"] < 0).sum()

    # Discount analysis
    positive_retail_discount += (
        chunk["RETAIL_DISC"] > 0
    ).sum()


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

display("\n1. DATASET SUMMARY")
display("-" * 40)
display(f"Total transaction records: {total_records}")

display("\n2. DUPLICATE ANALYSIS")
display("-" * 40)
display(f"Exact duplicate rows: {duplicate_records}")

display("\n3. QUANTITY ANALYSIS")
display("-" * 40)
display(f"Zero quantity: {zero_quantity}")
display(f"Negative quantity: {negative_quantity}")
display(f"Quantity above 100: {large_quantity}")

display("\n4. SALES ANALYSIS")
display("-" * 40)
display(f"Zero sales: {zero_sales}")
display(f"Negative sales: {negative_sales}")

display("\n5. DISCOUNT ANALYSIS")
display("-" * 40)
display(
    f"Positive retail discounts: {positive_retail_discount}"
)

display("\n" + "=" * 60)
display("       DATA VALIDATION COMPLETED")
display("=" * 60)


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

with open(report_path, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\nReport saved successfully!")
print(f"Location: {report_path}")