
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/supermarket_sales.csv")
df["Date"] = pd.to_datetime(df["Date"])

# 1. Daily Sales Trend
daily_sales = df.groupby("Date")["Total"].sum()

plt.figure(figsize=(10, 5))
plt.plot(daily_sales.index, daily_sales.values)
plt.title("Daily Supermarket Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/01_daily_sales_trend.png", dpi=300)
plt.close()

# 2. Product-wise Sales
product_sales = df.groupby("Product")["Total"].sum().sort_values()

plt.figure(figsize=(10, 5))
product_sales.plot(kind="barh")
plt.title("Sales by Product Category")
plt.xlabel("Total Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("outputs/02_product_sales.png", dpi=300)
plt.close()

# 3. Branch-wise Sales
branch_sales = df.groupby("Branch")["Total"].sum()

plt.figure(figsize=(7, 5))
branch_sales.plot(kind="bar")
plt.title("Sales by Branch")
plt.xlabel("Branch")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/03_branch_sales.png", dpi=300)
plt.close()

# 4. Payment Method Analysis
payment_sales = df.groupby("Payment")["Total"].sum()

plt.figure(figsize=(7, 5))
payment_sales.plot(kind="bar")
plt.title("Sales by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Total Sales")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/04_payment_method.png", dpi=300)
plt.close()

# 5. Customer Type Analysis
customer_sales = df.groupby("Customer")["Total"].sum()

plt.figure(figsize=(7, 5))
customer_sales.plot(kind="pie", autopct="%1.1f%%", startangle=90)
plt.title("Sales by Customer Type")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/05_customer_type.png", dpi=300)
plt.close()

# 6. Monthly Sales
df["Month"] = df["Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Total"].sum()

plt.figure(figsize=(11, 5))
plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
plt.title("Monthly Supermarket Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/06_monthly_sales.png", dpi=300)
plt.close()

print("All 6 charts created successfully!")
print("Check the outputs folder.")
