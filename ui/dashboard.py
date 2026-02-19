import streamlit as st
import requests

st.set_page_config(page_title="AI Banking Risk Dashboard", layout="centered")

st.title("🏦 AI Banking Risk & Compliance Dashboard")

st.markdown("Enter loan details below to evaluate risk.")

# -----------------------------
# Input Fields
# -----------------------------
amount = st.number_input("Transaction Amount", min_value=0.0, value=9000.0)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=550)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=350000.0)
annual_income = st.number_input("Annual Income", min_value=0.0, value=60000.0)

# -----------------------------
# Evaluate Button
# -----------------------------
if st.button("Evaluate Loan"):

    payload = {
        "amount": amount,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "annual_income": annual_income
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/evaluate-loan",
            json=payload
        )

        if response.status_code == 200:
            data = response.json()

            fraud_prob = data["fraud_probability"]
            decision = data["decision"]
            explanation = data.get("explanation", data.get("reason", ""))

            st.subheader("📊 Risk Evaluation Result")

            # -----------------------------
            # Risk Meter
            # -----------------------------
            st.metric("Fraud Probability", fraud_prob)

            # Progress bar (0 to 1)
            st.progress(min(fraud_prob, 1.0))

            # -----------------------------
            # Risk Level Badge
            # -----------------------------
            if fraud_prob > 0.75:
                st.error("🔴 High Risk")
            elif fraud_prob > 0.5:
                st.warning("🟡 Medium Risk")
            else:
                st.success("🟢 Low Risk")

            # -----------------------------
            # Final Decision Display
            # -----------------------------
            if decision == "REJECT":
                st.error(f"Decision: {decision}")
            elif decision == "MANUAL REVIEW":
                st.warning(f"Decision: {decision}")
            else:
                st.success(f"Decision: {decision}")

            # -----------------------------
            # Explanation
            # -----------------------------
            st.info(explanation)

        else:
            st.error("Backend Validation Error:")
            st.json(response.json())

    except Exception as e:
        st.error("Could not connect to backend API.")
        st.text(str(e))
