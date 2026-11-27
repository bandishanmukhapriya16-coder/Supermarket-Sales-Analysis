
# 🛒 Supermarket Sales Analysis Using Python

## Overview

This project analyzes supermarket sales data using Python and builds an interactive dashboard with Streamlit.

It helps explore sales trends, product performance, customer behaviour, and payment preferences.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

## Project Features

- Total sales overview
- Daily sales trend analysis
- Product-wise sales comparison
- Branch-wise sales analysis
- Customer analysis
- Payment method analysis
- Interactive filters
- Dataset download
- Machine learning model comparison
- Sales prediction

## Machine Learning Models

Four regression algorithms are compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared Score

## Project Structure

```text
Supermarket_Sales_Analysis/
│
├── app.py
├── generate_data.py
├── README.md
│
└── dataset/
    └── supermarket_sales.csv
```

## Installation

Install the required libraries:

```bash
py -m pip install streamlit pandas numpy matplotlib scikit-learn
```

## Run the Application

```bash
py -m streamlit run app.py
```

## Dataset

This project includes a generated sample supermarket dataset for demonstration and learning.

It is synthetic data, not actual supermarket transaction records.

## Conclusion

This project demonstrates how Python, data analysis, machine learning, and Streamlit can be combined to build an interactive supermarket sales analytics application.
