import joblib
import pandas as pd

# Load trained model
model = joblib.load("fraud_model.pkl")

print("Model loaded successfully.\n")

# Example new transaction input
new_transaction = {
    "amount": 9000,
    "credit_score": 550
}

# Convert to DataFrame
input_df = pd.DataFrame([new_transaction])

# Predict
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

print("Input Data:", new_transaction)
print("Fraud Prediction:", prediction)
print("Fraud Probability:", round(probability, 3))
