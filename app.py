
import streamlit as st
import pandas as pd
import pickle

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    padding: 2rem;
}

.title {
    text-align: center;
    color: #E63946;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 17px;
}

.risk-box {
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    margin-top: 25px;
}

.stButton > button {
    width: 100%;
    background-color: #E63946;
    color: white;
    font-weight: bold;
    border-radius: 8px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as file:
        artifacts = pickle.load(file)

    return (
        artifacts["model"],
        artifacts["scaler"],
        artifacts["features"]
    )


try:
    model, scaler, features = load_artifacts()
except Exception as e:
    st.error(f"Unable to load model.pkl: {e}")
    st.stop()

# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def get_prediction(raw_data):

    input_df = pd.DataFrame([raw_data])

    # One-hot encode categorical columns
    input_df = pd.get_dummies(
        input_df,
        columns=["cp", "slope", "thal"],
        dtype=int
    )

    # Match training feature columns
    input_df = input_df.reindex(
        columns=features,
        fill_value=0
    )

    # Apply saved scaler
    input_scaled = scaler.transform(input_df)

    # Predict class
    prediction = model.predict(input_scaled)[0]

    # Get probability for class 1
    class_index = list(model.classes_).index(1)
    probability = model.predict_proba(input_scaled)[0][class_index]

    return prediction, probability


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="title">❤️ Heart Disease Risk Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Heart Disease Prediction</div>',
    unsafe_allow_html=True
)

st.divider()

st.write(
    "Enter the patient's medical details below to receive a prediction from the trained machine learning model."
)

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.subheader("Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=1,
        max_value=120,
        value=45
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-Anginal Pain",
            "Asymptomatic"
        ]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        min_value=50,
        max_value=600,
        value=200
    )

with col2:
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0, 1]
    )

    restecg = st.selectbox(
        "Resting ECG Results",
        [0, 1, 2]
    )

    thalach = st.number_input(
        "Maximum Heart Rate Achieved",
        min_value=50,
        max_value=250,
        value=150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1]
    )

with col3:
    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        [0, 1, 2],
        format_func=lambda x: {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }[x]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3]
    )

    thal = st.selectbox(
        "Thalassemia",
        [
            "Normal",
            "Fixed Defect",
            "Reversible Defect"
        ]
    )

st.divider()

# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button("Predict Heart Disease"):

    sex_map = {
        "Male": 1,
        "Female": 0
    }

    cp_map = {
        "Typical Angina": 1,
        "Atypical Angina": 2,
        "Non-Anginal Pain": 3,
        "Asymptomatic": 4
    }

    thal_map = {
        "Normal": 2,
        "Fixed Defect": 1,
        "Reversible Defect": 3
    }

    raw_data = {
        "age": age,
        "sex": sex_map[sex],
        "cp": cp_map[cp],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal_map[thal]
    }

    try:
        prediction, probability = get_prediction(raw_data)

        if prediction == 1:
            risk_label = "Positive Prediction"
            risk_color = "#DC2626"
            guidance = (
                "The model predicted the presence of heart disease. "
                "This is not a diagnosis. Please seek evaluation "
                "from a qualified healthcare professional."
            )
        else:
            risk_label = "Negative Prediction"
            risk_color = "#16803C"
            guidance = (
                "The model did not predict heart disease. "
                "This does not rule out heart disease or replace "
                "medical evaluation."
            )

        # --------------------------------------------------
        # DISPLAY RESULT
        # --------------------------------------------------

        st.markdown(
            f"""
            <div class="risk-box"
                 style="border: 2px solid {risk_color};
                        background-color: rgba(128,128,128,0.06);">

                <h3 style="color: {risk_color};">
                    MODEL PREDICTION
                </h3>

                <h1 style="color: {risk_color};">
                    {risk_label}
                </h1>

                <hr>

                <h3>
                    Model Probability: {probability * 100:.2f}%
                </h3>

                <p>{guidance}</p>

            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Model probability is a raw model output, not a calibrated "
            "estimate of an individual's actual medical risk."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.warning(
    "Disclaimer: This application is an educational machine learning "
    "project. It is not a medical diagnostic tool. Predictions should "
    "not be used for medical decisions or as a substitute for "
    "professional medical advice."
)

st.caption("Developed as a Machine Learning Project")
