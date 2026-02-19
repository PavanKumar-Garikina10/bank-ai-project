import os
import json
import joblib
import pandas as pd
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------
# Initialize FastAPI
# ---------------------------------------------------
app = FastAPI(title="AI Banking Risk & Compliance API")

# ---------------------------------------------------
# Load Fraud Model (Docker-safe absolute path)
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "ml", "fraud_model.pkl")

fraud_model = joblib.load(MODEL_PATH)
print("Fraud model loaded successfully.")

# ---------------------------------------------------
# Audit Logging
# ---------------------------------------------------
def log_audit_entry(entry):
    log_file = os.path.join(BASE_DIR, "..", "audit_logs.json")

    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            try:
                logs = json.load(f)
            except:
                logs = []
    else:
        logs = []

    logs.append(entry)

    with open(log_file, "w") as f:
        json.dump(logs, f, indent=4)


# ---------------------------------------------------
# Request Schema (Strict Validation)
# ---------------------------------------------------
class LoanRequest(BaseModel):
    amount: float = Field(gt=0)
    credit_score: int = Field(ge=300, le=850)
    loan_amount: float = Field(gt=0)
    annual_income: float = Field(gt=0)


# ---------------------------------------------------
# API Health Check
# ---------------------------------------------------
@app.get("/")
def root():
    return {"message": "AI Banking Risk API is running"}


# ---------------------------------------------------
# Loan Evaluation Endpoint
# ---------------------------------------------------
@app.post("/evaluate-loan")
def evaluate_loan(request: LoanRequest):

    # STEP 1 — Fraud Prediction
    input_df = pd.DataFrame([{
        "amount": request.amount,
        "credit_score": request.credit_score
    }])

    fraud_probability = fraud_model.predict_proba(input_df)[0][1]
    fraud_probability = round(float(fraud_probability), 3)

    # STEP 2 — Deterministic Risk Logic (Production Safe)

    if fraud_probability >= 0.75:
        decision = "REJECT"
        explanation = "Fraud probability exceeds 0.75 threshold. High risk detected."

    elif 0.5 <= fraud_probability < 0.75:
        decision = "MANUAL REVIEW"
        explanation = "Fraud probability is in moderate risk range (0.5 - 0.75)."

    else:
        decision = "APPROVE"
        explanation = "Low fraud probability. Application approved."

    # STEP 3 — Audit Logging
    audit_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": request.dict(),
        "fraud_probability": fraud_probability,
        "decision": decision,
        "explanation": explanation
    }

    log_audit_entry(audit_entry)

    # STEP 4 — Final Response
    return {
        "fraud_probability": fraud_probability,
        "decision": decision,
        "explanation": explanation
    }
