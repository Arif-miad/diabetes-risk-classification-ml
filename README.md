# 🏥 End-to-End Diabetes Risk Prediction using Machine Learning

An end-to-end Machine Learning pipeline for predicting Diabetes Risk using metabolic and lifestyle indicators.

This project demonstrates a complete ML workflow — from Exploratory Data Analysis (EDA) to deployment-ready inference using saved model files.

---

## 📌 Project Overview

This healthcare-focused dataset simulates realistic metabolic and lifestyle patterns associated with diabetes development.

Each row represents an individual and includes:

- Physiological measurements (BMI, glucose, insulin, blood pressure)
- Lifestyle habits (physical activity, calorie intake, sleep, stress)
- Genetic factors (family history)
- Risk score and categorical risk level

The project focuses on **classification modeling** to predict:

> 🎯 `diabetes_risk_category`  
(Low Risk, Prediabetes, High Risk)

---

## 🚀 ML Pipeline Covered

✔ Data Cleaning  
✔ Exploratory Data Analysis (EDA)  
✔ Feature Engineering  
✔ Outlier Detection & IQR Capping  
✔ Label Encoding (All categorical features)  
✔ MinMax Scaling  
✔ Class Imbalance Handling using SMOTE  
✔ Training 5 Machine Learning Models  
✔ Model Comparison (Accuracy, Macro F1, AUC-ROC)  
✔ Confusion Matrix & ROC Curve  
✔ Best Model Selection  
✔ Saving model & preprocessing objects (.pkl)  
✔ Inference on new patient data  

---

## 📊 Models Used

- Logistic Regression  
- Random Forest  
- Gradient Boosting  
- Support Vector Machine (SVM)  
- K-Nearest Neighbors (KNN)

Model selection is based on **Macro F1 Score and AUC-ROC (One-vs-Rest)**.

---

## 🧠 Feature Engineering

Additional features created:

- `bmi_category`
- `bp_squared`

These engineered features help improve model performance.

---

## ⚖ Class Imbalance Handling

The dataset may contain class imbalance.  
To handle this:

> 🔹 SMOTE (Synthetic Minority Oversampling Technique) was applied to training data only.

---

## 📈 Evaluation Metrics

- Accuracy  
- Macro Precision  
- Macro Recall  
- Macro F1 Score  
- AUC-ROC (Multiclass OVR)  
- Confusion Matrix  

---

## 💾 Saved Files

After training, the following files are generated:

- `best_model.pkl`
- `scaler.pkl`
- `encoders.pkl`
- `target_encoder.pkl`
- `model_comparison.csv`

These files allow inference without retraining.

---

## 🔮 Inference Example

```python
best_model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

X_new_scaled = scaler.transform(new_data)
prediction = best_model.predict(X_new_scaled)
