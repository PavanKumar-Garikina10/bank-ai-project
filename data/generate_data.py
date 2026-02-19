import pandas as pd
import numpy as np

np.random.seed(42)

num_customers = 1000

# Create Customers
customers = pd.DataFrame({
    "customer_id": range(1, num_customers + 1),
    "income": np.random.randint(30000, 150000, num_customers),
    "credit_score": np.random.randint(300, 850, num_customers),
    "age": np.random.randint(21, 70, num_customers),
    "location": np.random.choice(["NY", "TX", "CA", "FL"], num_customers)
})

# Create Transactions
transactions = pd.DataFrame({
    "customer_id": np.random.randint(1, num_customers + 1, 5000),
    "amount": np.random.randint(10, 10000, 5000),
    "location": np.random.choice(["NY", "TX", "CA", "FL"], 5000)
})

# Merge transactions with customer info
transactions = transactions.merge(customers[["customer_id", "credit_score", "location"]], 
                                   on="customer_id", 
                                   suffixes=("_txn", "_cust"))

# Realistic Fraud Logic
transactions["is_fraud"] = np.where(
    ((transactions["amount"] > 8000) & (transactions["credit_score"] < 600)) |
    (np.random.rand(5000) < 0.02),
    1,
    0
)

# Clean up duplicate location columns
transactions = transactions.drop(columns=["location_cust"])

# Create Loans
loans = pd.DataFrame({
    "customer_id": np.random.randint(1, num_customers + 1, 1000),
    "loan_amount": np.random.randint(5000, 500000, 1000),
    "loan_type": np.random.choice(["Home", "Car", "Personal"], 1000)
})

customers.to_csv("customers.csv", index=False)
transactions.to_csv("transactions.csv", index=False)
loans.to_csv("loans.csv", index=False)

print("Improved banking data generated successfully.")
