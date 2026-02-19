import pandas as pd

# Load transaction data
transactions = pd.read_csv("../data/transactions.csv")

print("First 5 rows:")
print(transactions.head())

print("\nData Info:")
print(transactions.info())

print("\nFraud Distribution:")
print(transactions["is_fraud"].value_counts())
