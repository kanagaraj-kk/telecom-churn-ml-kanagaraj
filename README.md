# telecom-churn-ml-kanagaraj
📊 Telecom Customer Churn Prediction (End-to-End ML)
📌 Overview

This project builds an end-to-end Machine Learning product to predict customer churn for a telecom company.
It not only predicts churn probability but also explains why a customer is likely to churn and exposes predictions via a FastAPI REST API.

🎯 Business Problem

High customer churn leads to revenue loss and increased acquisition costs.

Goal:

Predict customers likely to churn

Understand churn drivers

Enable proactive retention strategies

📂 Dataset

The dataset contains:

Customer demographics

Services subscribed

Contract & billing information

Target variable: Churn (Yes/No)

🔍 Key EDA Insights

Month-to-month contracts have the highest churn

New customers churn more than loyal customers

Higher monthly charges increase churn risk

Fiber optic users show higher churn

🛠️ ML Pipeline

Data cleaning & preprocessing

Feature engineering (AvgMonthlySpend, Tenure Buckets)

Class imbalance handling using SMOTE

Models trained:

Logistic Regression

Random Forest (final model)

Evaluation using Recall, F1-Score, ROC-AUC

🔎 Explainability (SHAP)

Identified top churn drivers:

Contract type

Tenure

Monthly charges

Internet service

Global & local explanations using SHAP

🚀 API Deployment

Model deployed using FastAPI.

Endpoint

POST /predict

Sample Input
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 5,
  "PhoneService": "Yes",
  "InternetService": "Fiber optic",
  "Contract": "Month-to-month",
  "MonthlyCharges": 89.85
}

Sample Output
{
  "churn_probability": 0.81,
  "churn_risk": "High"
}


Swagger UI:

http://127.0.0.1:8000/docs

🧰 Tech Stack

Python • Pandas • NumPy • Scikit-learn • SHAP
FastAPI • Uvicorn • Joblib • Matplotlib • Seaborn

📈 Business Impact

Early identification of high-risk customers

Reduced churn-related revenue loss

Data-driven retention strategies