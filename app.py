
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Supermarket Sales Analysis",
    page_icon="🛒",
    layout="wide"
)


# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F1F5FB;
    color: #172B4D;
}

h1 {
    color: #123B60 !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

h2, h3, h4 {
    color: #174C78 !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #26364D !important;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #D5E1EF;
    box-shadow: 0 3px 10px rgba(20, 50, 80, 0.06);
}

[data-testid="stMetricLabel"] {
    color: #344563 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #075985 !important;
    font-weight: 800 !important;
}

[data-testid="stSidebar"] {
    background-color: #E1EAF7;
}

[data-testid="stSidebar"] * {
    color: #173B60 !important;
}

.stButton button {
    background-color: #087F8C;
    color: white !important;
    border-radius: 9px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #075B66;
    color: white !important;
}

.stTabs [data-baseweb="tab"] {
    color: #173B60 !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. TITLE
# ==========================================

st.title("🛒 Supermarket Sales Analysis")

st.markdown(
    "Explore supermarket sales, understand customer behaviour "
    "and discover useful business insights using Python."
)

st.divider()


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        "dataset/supermarket_sales.csv"
    )

    data["Date"] = pd.to_datetime(data["Date"])

    return data


df = load_data()


# ==========================================
# 5. SIDEBAR FILTERS
# ==========================================

st.sidebar.title("📊 Dashboard Filters")

branches = st.sidebar.multiselect(
    "Select Branch",
    sorted(df["Branch"].unique()),
    default=sorted(df["Branch"].unique())
)

products = st.sidebar.multiselect(
    "Select Product",
    sorted(df["Product"].unique()),
    default=sorted(df["Product"].unique())
)

filtered = df[
    (df["Branch"].isin(branches)) &
    (df["Product"].isin(products))
]

if filtered.empty:

    st.warning("Please select at least one branch and product.")

    st.stop()


# ==========================================
# 6. SALES OVERVIEW
# ==========================================

st.header("📈 Sales Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Sales",
    f"${filtered['Total'].sum():,.2f}"
)

c2.metric(
    "Transactions",
    f"{len(filtered):,}"
)

c3.metric(
    "Average Sales",
    f"${filtered['Total'].mean():,.2f}"
)

c4.metric(
    "Units Sold",
    f"{filtered['Quantity'].sum():,}"
)


# ==========================================
# 7. DAILY SALES TREND
# ==========================================

st.divider()

st.header("📅 Daily Sales Trend")

daily_sales = (
    filtered.groupby("Date")["Total"]
    .sum()
    .sort_index()
)

fig, ax = plt.subplots(figsize=(12, 4))

fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")

ax.plot(
    daily_sales.index,
    daily_sales.values,
    linewidth=2,
    color="#087F8C"
)

ax.set_xlabel("Date", color="#172B4D")
ax.set_ylabel("Sales ($)", color="#172B4D")
ax.set_title("Daily Sales", color="#123B60")

ax.tick_params(colors="#26364D")
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)


# ==========================================
# 8. PRODUCT AND BRANCH ANALYSIS
# ==========================================

st.divider()

st.header("🏪 Product and Branch Analysis")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Sales by Product")

    product_sales = (
        filtered.groupby("Product")["Total"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(product_sales, width="stretch")

with col2:

    st.subheader("Sales by Branch")

    branch_sales = (
        filtered.groupby("Branch")["Total"]
        .sum()
    )

    st.bar_chart(branch_sales, width="stretch")


# ==========================================
# 9. CUSTOMER ANALYSIS
# ==========================================

st.divider()

st.header("👥 Customer Analysis")

col3, col4 = st.columns(2)

with col3:

    st.subheader("Sales by Customer Type")

    customer_sales = (
        filtered.groupby("Customer")["Total"]
        .sum()
    )

    st.bar_chart(customer_sales, width="stretch")

with col4:

    st.subheader("Payment Method Analysis")

    payment_sales = (
        filtered.groupby("Payment")["Total"]
        .sum()
    )

    st.bar_chart(payment_sales, width="stretch")


# ==========================================
# 10. DATASET PREVIEW
# ==========================================

st.divider()

st.header("📋 Dataset Preview")

st.dataframe(
    filtered.head(20),
    width="stretch"
)

st.download_button(
    label="⬇ Download Filtered Dataset",
    data=filtered.to_csv(index=False),
    file_name="filtered_sales.csv",
    mime="text/csv"
)


# ==========================================
# 11. MACHINE LEARNING
# ==========================================

st.divider()

st.header("🤖 Machine Learning Model Comparison")

st.write(
    "Four machine learning models are used to estimate "
    "supermarket transaction sales."
)

features = [
    "Branch",
    "Product",
    "Customer",
    "Payment",
    "Unit_Price",
    "Quantity",
    "Discount"
]

X = df[features]

y = df["Total"]

# Convert categorical values into numerical values
X = pd.get_dummies(
    X,
    drop_first=True
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 12. DEFINE MODELS
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )

}


# ==========================================
# 13. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

trained_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({

        "Model": name,

        "MAE": round(mae, 2),

        "RMSE": round(rmse, 2),

        "R2 Score": round(r2, 3)

    })

    trained_models[name] = model


# ==========================================
# 14. DISPLAY MODEL RESULTS
# ==========================================

results_df = pd.DataFrame(results)

st.subheader("📊 Model Performance")

st.dataframe(
    results_df,
    width="stretch"
)

st.caption(
    "Lower MAE and RMSE indicate smaller prediction errors. "
    "Higher R² indicates a better model fit."
)

st.subheader("Model Error Comparison")

st.bar_chart(
    results_df.set_index("Model")[["MAE", "RMSE"]],
    width="stretch"
)


# ==========================================
# 15. SALES PREDICTION
# ==========================================

st.divider()

st.header("🔮 Predict Supermarket Sales")

st.write(
    "Enter transaction details to estimate the total sales."
)

col1, col2, col3 = st.columns(3)

with col1:

    branch = st.selectbox(
        "Branch",
        sorted(df["Branch"].unique())
    )

    product = st.selectbox(
        "Product",
        sorted(df["Product"].unique())
    )

    customer = st.selectbox(
        "Customer Type",
        ["Member", "Normal"]
    )

with col2:

    payment = st.selectbox(
        "Payment Method",
        ["Cash", "Credit Card", "E-wallet"]
    )

    unit_price = st.number_input(
        "Unit Price",
        min_value=1.0,
        value=50.0
    )

    quantity = st.number_input(
        "Quantity",
        min_value=1,
        max_value=20,
        value=3
    )

with col3:

    discount = st.selectbox(
        "Discount",
        [0.0, 0.05, 0.10, 0.15]
    )

    selected_model = st.selectbox(
        "Choose Model",
        list(models.keys())
    )


# ==========================================
# 16. PREDICTION BUTTON
# ==========================================

if st.button("Predict Sales"):

    sample = pd.DataFrame([{

        "Branch": branch,

        "Product": product,

        "Customer": customer,

        "Payment": payment,

        "Unit_Price": unit_price,

        "Quantity": quantity,

        "Discount": discount

    }])

    sample = pd.get_dummies(
        sample,
        drop_first=True
    )

    sample = sample.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    prediction = trained_models[
        selected_model
    ].predict(sample)[0]

    st.success(
        f"Estimated Transaction Total: ${prediction:,.2f}"
    )


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <h4 style="color:#174C78;">
        Supermarket Sales Analysis
    </h4>
    <p style="color:#26364D;">
        Built using Python, Pandas, Scikit-learn and Streamlit
    </p>
</div>
""", unsafe_allow_html=True)
