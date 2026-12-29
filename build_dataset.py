import pandas as pd
import numpy as np
import os

# ==========================================================
# PRICELYTICS AI
# BUILD ANALYTICAL DATASET
# ==========================================================

print("=" * 65)
print("                  PRICELYTICS AI")
print("              ANALYTICAL DATASET BUILDER")
print("=" * 65)

# File paths
DATA_PATH = "data/raw/"
OUTPUT_PATH = "data/processed/"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ----------------------------------------------------------
# 1. LOAD DATASETS
# ----------------------------------------------------------

print("\n1. LOADING DATASETS...")

transactions = pd.read_csv(
    DATA_PATH + "transaction_data.csv"
)

products = pd.read_csv(
    DATA_PATH + "product.csv"
)

causal = pd.read_csv(
    DATA_PATH + "causal_data.csv"
)

print("Transaction records:", len(transactions))
print("Product records:", len(products))
print("Promotion records:", len(causal))

# ----------------------------------------------------------
# 2. CHECK REQUIRED COLUMNS
# ----------------------------------------------------------

required_transaction = [
    "PRODUCT_ID",
    "WEEK_NO",
    "QUANTITY",
    "SALES_VALUE",
    "COUPON_MATCH_DISC"
]

required_product = [
    "PRODUCT_ID",
    "COMMODITY_DESC"
]

required_causal = [
    "PRODUCT_ID",
    "WEEK_NO",
    "DISPLAY",
    "MAILER"
]

for column in required_transaction:
    if column not in transactions.columns:
        raise ValueError(
            f"Missing transaction column: {column}"
        )

for column in required_product:
    if column not in products.columns:
        raise ValueError(
            f"Missing product column: {column}"
        )

for column in required_causal:
    if column not in causal.columns:
        raise ValueError(
            f"Missing promotion column: {column}"
        )

# ----------------------------------------------------------
# 3. CLEAN TRANSACTION DATA
# ----------------------------------------------------------

print("\n2. CLEANING TRANSACTION DATA...")

transactions = transactions.copy()

transactions = transactions[
    (transactions["QUANTITY"] > 0) &
    (transactions["SALES_VALUE"] > 0)
].copy()

print("Valid transaction records:", len(transactions))

# ----------------------------------------------------------
# 4. CALCULATE PRODUCT PRICE
# ----------------------------------------------------------

print("\n3. CALCULATING PRODUCT PRICES...")

# Calculate loyalty-card paid price per unit.
# COUPON_MATCH_DISC is negative in this dataset.

transactions["PRICE"] = (
    transactions["SALES_VALUE"] -
    transactions["COUPON_MATCH_DISC"]
) / transactions["QUANTITY"]

# Remove invalid prices
transactions = transactions[
    (transactions["PRICE"] > 0) &
    (transactions["PRICE"] < 1000)
].copy()

print("Valid price records:", len(transactions))

# ----------------------------------------------------------
# 5. MERGE PRODUCT INFORMATION
# ----------------------------------------------------------

print("\n4. MERGING PRODUCT INFORMATION...")

transactions = transactions.merge(
    products[["PRODUCT_ID", "COMMODITY_DESC"]],
    on="PRODUCT_ID",
    how="inner"
)

# Select soft drinks category
transactions = transactions[
    transactions["COMMODITY_DESC"]
    .str.contains("SOFT DRINK", case=False, na=False)
].copy()

print("Soft drink transaction records:", len(transactions))

# ----------------------------------------------------------
# 6. AGGREGATE TRANSACTIONS BY PRODUCT AND WEEK
# ----------------------------------------------------------

print("\n5. CREATING WEEKLY PRODUCT DATA...")

transactions["TOTAL_VALUE"] = (
    transactions["PRICE"] *
    transactions["QUANTITY"]
)

weekly_data = transactions.groupby(
    ["PRODUCT_ID", "WEEK_NO"]
).agg(
    QUANTITY=("QUANTITY", "sum"),
    TOTAL_VALUE=("TOTAL_VALUE", "sum")
).reset_index()

# Calculate weighted average price
weekly_data["PRICE"] = (
    weekly_data["TOTAL_VALUE"] /
    weekly_data["QUANTITY"]
)

weekly_data.drop(
    columns=["TOTAL_VALUE"],
    inplace=True
)

print("Weekly product records:", len(weekly_data))

# ----------------------------------------------------------
# 7. PROCESS PROMOTION DATA
# ----------------------------------------------------------

print("\n6. PROCESSING PROMOTION DATA...")

causal["DISPLAY"] = pd.to_numeric(
    causal["DISPLAY"],
    errors="coerce"
).fillna(0)

causal["MAILER"] = pd.to_numeric(
    causal["MAILER"],
    errors="coerce"
).fillna(0)

promotion_data = causal.groupby(
    ["PRODUCT_ID", "WEEK_NO"]
).agg(
    DISPLAY_SHARE=("DISPLAY", "mean"),
    MAILER_SHARE=("MAILER", "mean")
).reset_index()

print("Promotion records:", len(promotion_data))

# ----------------------------------------------------------
# 8. MERGE PROMOTION INFORMATION
# ----------------------------------------------------------

print("\n7. MERGING PROMOTION INFORMATION...")

weekly_data = weekly_data.merge(
    promotion_data,
    on=["PRODUCT_ID", "WEEK_NO"],
    how="left"
)

weekly_data["DISPLAY_SHARE"] = (
    weekly_data["DISPLAY_SHARE"].fillna(0)
)

weekly_data["MAILER_SHARE"] = (
    weekly_data["MAILER_SHARE"].fillna(0)
)

# ----------------------------------------------------------
# 9. ADD PRODUCT INFORMATION
# ----------------------------------------------------------

weekly_data = weekly_data.merge(
    products[
        ["PRODUCT_ID", "COMMODITY_DESC"]
    ].drop_duplicates("PRODUCT_ID"),
    on="PRODUCT_ID",
    how="left"
)

# ----------------------------------------------------------
# 10. CREATE LOG VARIABLES
# ----------------------------------------------------------

print("\n8. CREATING LOG VARIABLES...")

weekly_data = weekly_data[
    (weekly_data["QUANTITY"] > 0) &
    (weekly_data["PRICE"] > 0)
].copy()

weekly_data["LOG_QUANTITY"] = np.log(
    weekly_data["QUANTITY"]
)

weekly_data["LOG_PRICE"] = np.log(
    weekly_data["PRICE"]
)

# ----------------------------------------------------------
# 11. FINAL DATA VALIDATION
# ----------------------------------------------------------

print("\n9. FINAL DATA VALIDATION...")

print(
    "Missing values:",
    weekly_data.isnull().sum().sum()
)

print(
    "Duplicate product-week rows:",
    weekly_data.duplicated(
        subset=["PRODUCT_ID", "WEEK_NO"]
    ).sum()
)

print("Total final records:", len(weekly_data))
print("Unique products:", weekly_data["PRODUCT_ID"].nunique())
print("Unique weeks:", weekly_data["WEEK_NO"].nunique())

# ----------------------------------------------------------
# 12. SAVE DATASET
# ----------------------------------------------------------

output_file = OUTPUT_PATH + "soft_drinks_weekly.csv"

weekly_data.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 65)
print("          ANALYTICAL DATASET CREATED SUCCESSFULLY")
print("=" * 65)

print("\nSaved file:", output_file)

print("\nFINAL DATASET PREVIEW:")
print(weekly_data.head(10).to_string(index=False))

print("\nDATASET SUMMARY:")
print(weekly_data.describe().round(3))

print("\nPROCESS COMPLETED!")