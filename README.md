# 📊 Customer Churn Prediction System

An end-to-end machine learning project that predicts whether a telecom
customer is likely to **churn** (cancel their subscription), based on
account, service, and billing information.

Built with: **Python, Pandas, Scikit-learn, XGBoost, SHAP-style feature
importance, Matplotlib/Seaborn, and Streamlit.**

---

## 🎯 Project Overview

Customer churn is one of the most important business problems in
subscription-based industries. This project covers the **full machine
learning lifecycle**:

1. **Data Cleaning & Preprocessing** – handling missing values, encoding
   categorical features, feature scaling.
2. **Exploratory Data Analysis (EDA)** – distribution plots, correlation
   analysis.
3. **Statistical Hypothesis Testing** – T-test and Chi-square tests to
   validate which features significantly affect churn.
4. **Model Training & Comparison** – Logistic Regression, Decision Tree,
   Random Forest, and XGBoost.
5. **Model Evaluation** – Accuracy, Precision, Recall, F1-score, ROC-AUC,
   Confusion Matrix.
6. **Feature Importance Analysis** – identifying the strongest churn
   drivers.
7. **Deployment** – an interactive Streamlit web app for real-time churn
   prediction.

---

## 📁 Project Structure

```
churn_project/
├── data/
│   ├── Telco-Customer-Churn.csv      # raw dataset
│   ├── cleaned_churn.csv             # cleaned dataset (generated)
│   ├── model_comparison.csv          # model metrics (generated)
│   └── figures/                      # plots (generated)
├── notebooks/
│   ├── 01_eda_and_stats.py           # EDA + hypothesis testing
│   └── 02_model_training.py          # model training + evaluation
├── models/                            # trained models (generated)
├── app/
│   └── app.py                         # Streamlit prediction app
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**IBM Telco Customer Churn Dataset** — 7,043 customers, 21 features
including demographics, account info (tenure, contract type), services
subscribed (internet, phone, streaming), and billing (monthly/total
charges).

Target variable: `Churn` (Yes/No)

---

## 🔬 Key Findings

- **Churn rate:** ~26.6% of customers churned.
- **T-test:** Customers who churn have significantly lower average
  tenure (≈18 months) vs. retained customers (≈38 months), p < 0.001.
- **Chi-square test:** Contract type is strongly associated with churn
  (p < 0.001) — month-to-month customers churn far more than 1-year/2-year
  contract customers.
- **Chi-square test:** Internet service type is also significantly
  associated with churn — Fiber optic customers churn more than DSL/No
  internet customers.
- **Top churn drivers (feature importance):** Contract type, tenure,
  Online Security, Tech Support, Monthly/Total Charges.

---

## 🤖 Model Performance

| Model               | Accuracy | Precision | Recall | F1   | ROC-AUC |
|---------------------|----------|-----------|--------|------|---------|
| Logistic Regression | 0.794    | 0.624     | 0.564  | 0.593| 0.835   |
| XGBoost             | 0.784    | 0.611     | 0.513  | 0.558| 0.829   |
| Random Forest       | 0.786    | 0.624     | 0.492  | 0.550| 0.829   |
| Decision Tree       | 0.778    | 0.596     | 0.513  | 0.552| 0.809   |

*(Random Forest is used in the deployed app for a good balance of
accuracy and interpretability.)*

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the EDA + statistical analysis
```bash
cd notebooks
python 01_eda_and_stats.py
```
This generates `cleaned_churn.csv` and plots in `data/figures/`.

### 4. Train the models
```bash
python 02_model_training.py
```
This trains all 4 models, saves them to `models/`, and generates
evaluation plots + `model_comparison.csv`.

### 5. Run the Streamlit app
```bash
cd ../app
streamlit run app.py
```
Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## 🧠 Concepts Demonstrated

- Data preprocessing & feature engineering
- Probability & statistics (hypothesis testing: t-test, chi-square)
- Supervised classification (Logistic Regression, Tree-based ensembles,
  Gradient Boosting)
- Model evaluation beyond accuracy (precision/recall trade-offs, ROC-AUC)
- Feature importance & model interpretability
- Model deployment with Streamlit

---

## 📌 Future Improvements

- Hyperparameter tuning with GridSearchCV / Optuna
- SHAP-based individual prediction explanations
- Class imbalance handling (SMOTE)
- Deploy on Streamlit Community Cloud for public access

---

## 👩‍💻 Author

**Pathuri Naga Lakshmi**
B.Tech Computer Science, Amrita Vishwa Vidyapeetham
