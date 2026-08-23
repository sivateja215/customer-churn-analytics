import pandas as pd
import numpy as np

print("=" * 50)
print("CUSTOMER CHURN & RETENTION ANALYTICS")
print("=" * 50)

# Load dataset
df = pd.read_csv("data/telco_customer_churn_500.csv")

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values after conversion
print("\nMissing Values After TotalCharges Conversion:")
print(df.isnull().sum())

# Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

print("\nShape After Cleaning:", df.shape)

# Create useful columns
df["Churn_Flag"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

df["Monthly_Revenue"] = df["MonthlyCharges"]

df["Tenure_Years"] = df["tenure"] / 12

# Business metrics
total_customers = df["customerID"].nunique()
churned_customers = df[df["Churn"] == "Yes"]["customerID"].nunique()
retained_customers = df[df["Churn"] == "No"]["customerID"].nunique()

churn_rate = (churned_customers / total_customers) * 100
retention_rate = (retained_customers / total_customers) * 100

total_monthly_revenue = df["MonthlyCharges"].sum()
churned_monthly_revenue = df.loc[
    df["Churn"] == "Yes",
    "MonthlyCharges"
].sum()

average_monthly_charge = df["MonthlyCharges"].mean()
average_tenure = df["tenure"].mean()

print("\n" + "=" * 50)
print("BUSINESS METRICS")
print("=" * 50)

print("Total Customers:", total_customers)
print("Churned Customers:", churned_customers)
print("Retained Customers:", retained_customers)
print("Churn Rate:", round(churn_rate, 2), "%")
print("Retention Rate:", round(retention_rate, 2), "%")
print("Total Monthly Revenue:", round(total_monthly_revenue, 2))
print("Monthly Revenue from Churned Customers:",
      round(churned_monthly_revenue, 2))
print("Average Monthly Charge:",
      round(average_monthly_charge, 2))
print("Average Customer Tenure:",
      round(average_tenure, 2), "months")

# Churn by contract
contract_churn = (
    df.groupby("Contract")["Churn_Flag"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("CHURN RATE BY CONTRACT")
print("=" * 50)
print(contract_churn)

# Churn by internet service
internet_churn = (
    df.groupby("InternetService")["Churn_Flag"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("CHURN RATE BY INTERNET SERVICE")
print("=" * 50)
print(internet_churn)

# Churn by payment method
payment_churn = (
    df.groupby("PaymentMethod")["Churn_Flag"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

print("\n" + "=" * 50)
print("CHURN RATE BY PAYMENT METHOD")
print("=" * 50)
print(payment_churn)

# Churn by senior citizen
senior_churn = (
    df.groupby("SeniorCitizen")["Churn_Flag"]
    .mean()
    .mul(100)
)

print("\n" + "=" * 50)
print("CHURN RATE BY SENIOR CITIZEN STATUS")
print("=" * 50)
print(senior_churn)

# Churn by tenure group
df["Tenure_Group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-72 Months"
    ]
)

tenure_churn = (
    df.groupby("Tenure_Group", observed=True)["Churn_Flag"]
    .mean()
    .mul(100)
)

print("\n" + "=" * 50)
print("CHURN RATE BY TENURE")
print("=" * 50)
print(tenure_churn)

# Top churn-risk segments
print("\n" + "=" * 50)
print("CHURN ANALYSIS COMPLETE")
print("=" * 50)

# Save cleaned data
df.to_csv(
    "data/cleaned_telco_churn.csv",
    index=False
)

print("\nCleaned dataset saved to:")
print("data/cleaned_telco_churn.csv")