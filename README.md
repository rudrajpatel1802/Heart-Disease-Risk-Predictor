# ❤️ Heart Disease Risk Predictor

## 📌 Overview

Heart Disease Risk Predictor is a machine learning-based web application that analyzes patient health data and predicts the probability of heart disease.

The system uses a trained model along with proper preprocessing techniques such as encoding, scaling, and feature alignment to ensure accurate predictions.

---

## 🚀 Features

* 🧠 Machine Learning-based risk prediction
* 📊 Probability score for heart disease
* ⚠ Risk classification (Low Risk / High Risk)
* 🧮 Data preprocessing (encoding, scaling, alignment)
* 🎯 User-friendly input interface
* 🎨 Clean and interactive UI using Streamlit

---

## 🧠 Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* Pickle

---

## ⚙ How It Works

1. User inputs patient health data (age, cholesterol, blood pressure, etc.)
2. Data is preprocessed using:

   * One-hot encoding
   * Feature alignment
   * Scaling
3. The trained ML model predicts heart disease probability
4. Output includes:

   * Risk percentage
   * Risk level (Low / High)
   * Guidance message

---

## 📂 Project Files

* `app.py` → Main application
* `model.pkl` → Trained ML model with scaler & features

---

## ▶️ How to Run

```bash id="hr1"
pip install streamlit pandas numpy scikit-learn
streamlit run app.py
```

---

## ⚠ Disclaimer

This project is for educational purposes only and is not a substitute for professional medical advice.

---

## 👨‍💻 Author

Rudra Patel
AIML Engineering Student
