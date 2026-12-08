# ❤️ Heart Disease Risk Predictor

A machine learning-based web application that predicts the presence of heart disease based on patient health parameters. Built using Python, Scikit-learn, and Streamlit.

## 📌 Project Overview

The Heart Disease Risk Predictor uses a trained Random Forest Classification model to analyze medical attributes and generate a prediction.

Users can enter patient information through an interactive Streamlit interface and receive a positive or negative prediction along with the model's probability output.

## ✨ Features

- Interactive Streamlit web application
- Prediction using a Random Forest Classifier
- 13 patient health-related input features
- Data preprocessing and categorical encoding
- Feature scaling using StandardScaler
- Model probability output
- Clear prediction results and medical disclaimer

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Pickle

## 🧠 Machine Learning Workflow

1. Load and inspect the heart disease dataset.
2. Remove records with invalid `ca` values.
3. Apply one-hot encoding to categorical features.
4. Split the data into training and testing sets.
5. Scale features using StandardScaler.
6. Balance the training data using minority-class upsampling.
7. Train a Random Forest Classifier.
8. Evaluate the model using classification metrics.
9. Save the trained model, scaler, and feature names using Pickle.

## 📊 Model Evaluation

The model was evaluated using a separate test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 98.60% |
| Test Samples | 500 |
| Correct Predictions | 493 |
| Incorrect Predictions | 7 |

**Confusion Matrix:**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 210 | 0 |
| Actual Positive | 7 | 283 |

*Results are from one train-test split and do not establish clinical performance.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rudrajpatel1802/Heart-Disease-Risk-Predictor.git
```

### 2. Navigate to the Project Folder

```bash
cd Heart-Disease-Risk-Predictor
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📁 Project Structure

```text
Heart-Disease-Risk-Predictor/
│
├── app.py
├── train_model.py
├── model.pkl
├── heart.csv
├── requirements.txt
└── README.md
```

## ⚠️ Disclaimer

This project is developed for educational and machine learning demonstration purposes only. It is not a medical diagnostic tool. Predictions should not be used for medical decisions or as a substitute for professional medical advice.

## 👨‍💻 Author

**Rudra Patel**

- GitHub: [rudrajpatel1802](https://github.com/rudrajpatel1802)
