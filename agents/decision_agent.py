import sys
import os
import joblib
import pandas as pd
import ollama

# Add project root to path
sys.path.append(os.path.abspath(".."))

# Import RAG retrieval function
from rag.rag_engine import retrieve_policy_context

# Load fraud model
model_path = os.path.join("..", "ml", "fraud_model.pkl")
fraud_model = joblib.load(model_path)

print("Fraud model loaded.\n")

# Example loan application
loan_application = {
    "amount": 9000,
    "credit_score": 550,
    "loan_amount": 350000,
    "annual_income": 60000
}

print("Loan Application:", loan_application)

# ----------------------------
# STEP 1: Fraud Prediction
# ----------------------------
input_df = pd.DataFrame([{
    "amount": loan_application["amount"],
    "credit_score": loan_application["credit_score"]
}])

fraud_probability = fraud_model.predict_proba(input_df)[0][1]

print("Fraud Probability:", round(fraud_probability, 3))

# ----------------------------
# STEP 2: Retrieve Policy Context (RAG)
# ----------------------------

query = f"What should happen if fraud probability is {round(fraud_probability,3)}?"

policy_context = retrieve_policy_context(query)

print("\nRetrieved Policy Context:\n")
print(policy_context)

# ----------------------------
# STEP 3: LLM Decision
# ----------------------------

prompt = f"""
You are a banking AI decision assistant.

Loan Details:
- Transaction Amount: {loan_application["amount"]}
- Credit Score: {loan_application["credit_score"]}
- Loan Amount: {loan_application["loan_amount"]}
- Annual Income: {loan_application["annual_income"]}
- Fraud Probability: {round(fraud_probability,3)}

Policy Context:
{policy_context}

Based strictly on the policy context, decide:
- APPROVE
- MANUAL REVIEW
- REJECT

First state the decision clearly.
Then provide reasoning.
"""

response = ollama.chat(
    model="llama3",
    messages=[{"role": "user", "content": prompt}]
)

print("\nFinal AI Decision:\n")
print(response["message"]["content"])
