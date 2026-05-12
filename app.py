"""
app.py
------
Flask web application for Customer Churn Prediction.

Routes:
  GET  /          -> Render input form
  POST /predict   -> Accept form data and return prediction

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# -- Load the trained model once at startup -----------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.pkl not found. Please run  `python train_model.py`  first."
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order must match what was used during training
FEATURE_COLUMNS = [
    "Age", "Gender", "Annual_Income", "Spending_Score",
    "Membership_Years", "Online_Purchases", "Discount_Usage",
]

print("  Model loaded successfully.")


@app.route("/")
def index():
    """Render the customer details input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Read form values -> build feature DataFrame -> run model -> show result.

    Form fields:
        age, gender, annual_income, spending_score,
        membership_years, online_purchases, discount_usage
    """
    try:
        # -- Parse form inputs ------------------------------------------------
        age              = float(request.form["age"])
        gender           = int(request.form["gender"])       # 0=Male, 1=Female
        annual_income    = float(request.form["annual_income"])
        spending_score   = float(request.form["spending_score"])
        membership_years = float(request.form["membership_years"])
        online_purchases = float(request.form["online_purchases"])
        discount_usage   = float(request.form["discount_usage"])  # 0.0-1.0

        # -- Build feature DataFrame (column names must match training) --------
        features = pd.DataFrame([[
            age, gender, annual_income, spending_score,
            membership_years, online_purchases, discount_usage,
        ]], columns=FEATURE_COLUMNS)

        # -- Predict ----------------------------------------------------------
        prediction  = model.predict(features)[0]         # 0 or 1
        probability = model.predict_proba(features)[0]   # [prob_0, prob_1]

        churn_prob    = round(probability[1] * 100, 1)
        no_churn_prob = round(probability[0] * 100, 1)
        result        = "Churn" if prediction == 1 else "No Churn"

        return render_template(
            "index.html",
            result=result,
            churn_prob=churn_prob,
            no_churn_prob=no_churn_prob,
            form_data=request.form,
        )

    except Exception as e:
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
