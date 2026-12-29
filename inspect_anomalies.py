import pandas as pd

print("=" * 60)
print("       PRICELYTICS AI")
print("       DATA ANOMALY INVESTIGATION")
print("=" * 60)

# Load datasets
transactions = pd.read_csv(
    "data/raw/transaction_data.csv"
)

products = pd.read_csv(
    "data/raw/product.csv"
)

# Merge product information
data = transactions.merge(
    products[["PRODUCT_ID", "COMMODITY_DESC"]],
    on="PRODUCT_ID",
    how="left"
)

# --------------------------------------------------
# 1. ZERO QUANTITY RECORDS
# --------------------------------------------------

print("\n1. ZERO QUANTITY RECORDS")

zero_quantity = data[data["QUANTITY"] == 0]

print("Total:", len(zero_quantity))
print(zero_quantity[
    ["PRODUCT_ID", "QUANTITY", "SALES_VALUE",
     "COMMODITY_DESC"]
].head(10).to_string(index=False))


# --------------------------------------------------
# 2. HIGH QUANTITY RECORDS
# --------------------------------------------------

print("\n2. HIGH QUANTITY RECORDS")

high_quantity = data[data["QUANTITY"] > 100]

print("Total:", len(high_quantity))

print("\nProduct category distribution:")

print(
    high_quantity["COMMODITY_DESC"]
    .value_counts()
    .head(15)
)


# --------------------------------------------------
# 3. ZERO SALES WITH POSITIVE QUANTITY
# --------------------------------------------------

print("\n3. ZERO SALES WITH POSITIVE QUANTITY")

zero_sales = data[
    (data["SALES_VALUE"] == 0) &
    (data["QUANTITY"] > 0)
]

print("Total:", len(zero_sales))

print(zero_sales[
    ["PRODUCT_ID", "QUANTITY", "SALES_VALUE",
     "COMMODITY_DESC"]
].head(10).to_string(index=False))


# --------------------------------------------------
# 4. POSITIVE RETAIL DISCOUNTS
# --------------------------------------------------

print("\n4. POSITIVE RETAIL DISCOUNTS")

positive_discount = data[
    data["RETAIL_DISC"] > 0
]

print("Total:", len(positive_discount))

print(positive_discount[
    ["PRODUCT_ID", "QUANTITY", "SALES_VALUE",
     "RETAIL_DISC", "COUPON_DISC",
     "COUPON_MATCH_DISC", "COMMODITY_DESC"]
].head(20).to_string(index=False))

# --------------------------------------------------
# 6. DETAILED POSITIVE DISCOUNT INVESTIGATION
# --------------------------------------------------

print("\n6. DETAILED POSITIVE DISCOUNT INVESTIGATION")

actual_positive_discount = data[
    data["RETAIL_DISC"] > 0.000001
].copy()

print(
    "\nActual positive discount records:",
    len(actual_positive_discount)
)

print(
    actual_positive_discount[
        [
            "BASKET_ID",
            "PRODUCT_ID",
            "QUANTITY",
            "SALES_VALUE",
            "RETAIL_DISC",
            "COUPON_DISC",
            "COUPON_MATCH_DISC",
            "COMMODITY_DESC"
        ]
    ].to_string(index=False)
)

print("\nDiscount category distribution:")

print(
    actual_positive_discount[
        "COMMODITY_DESC"
    ].value_counts()
)

# --------------------------------------------------
# 5. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 60)
print("ANOMALY INVESTIGATION COMPLETED")
print("=" * 60)