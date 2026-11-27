
import pandas as pd
import numpy as np

np.random.seed(42)

n = 1200

products = [
    "Food and beverages",
    "Fashion accessories",
    "Electronic accessories",
    "Home and lifestyle",
    "Sports and travel",
    "Health and beauty"
]

data = {
    "Date": pd.date_range("2025-01-01", periods=n, freq="D"),
    "Branch": np.random.choice(["A", "B", "C"], n),
    "Product": np.random.choice(products, n),
    "Customer": np.random.choice(["Member", "Normal"], n),
    "Payment": np.random.choice(
        ["Cash", "Credit Card", "E-wallet"], n
    ),
    "Unit_Price": np.random.uniform(10, 100, n).round(2),
    "Quantity": np.random.randint(1, 11, n),
    "Discount": np.random.choice(
        [0, 0.05, 0.10, 0.15], n
    )
}

df = pd.DataFrame(data)

df["Total"] = (
    df["Unit_Price"] *
    df["Quantity"] *
    (1 - df["Discount"])
).round(2)

df.to_csv("dataset/supermarket_sales.csv", index=False)

print("Dataset created successfully!")
print(df.head())
