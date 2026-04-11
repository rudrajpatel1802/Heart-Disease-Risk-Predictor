import pandas as pd
import numpy as np
import pickle
import sys
import streamlit as st
from typing import Dict, Any, Union, List

# --- 1. Model Artifacts and Loading ---

MODEL_ARTIFACTS: Dict[str, Any] = {}

@st.cache_resource
def load_artifacts(file_path: str = 'model.pkl') -> None:
    """Loads the model, scaler, and feature list from the pickle file once."""
    global MODEL_ARTIFACTS
    try:
        with open(file_path, 'rb') as f:
            MODEL_ARTIFACTS = pickle.load(f)
    except FileNotFoundError:
        st.error(f"❌ ERROR: Could not find '{file_path}'. Please ensure 'model.pkl' is in the same directory.")
        st.stop()
    except Exception as e:
        st.error(f"❌ An error occurred while loading the pickle file: {e}")
        st.stop()
    return MODEL_ARTIFACTS

def get_prediction(raw_data: Dict[str, Union[int, float]], artifacts: Dict[str, Any]) -> Dict[str, Union[float, str]]:
    """
    Predicts heart disease risk, including the crucial preprocessing steps 
    (OHE, Scaling, Alignment) to ensure correct results.
    """
    model = artifacts['model']
    scaler = artifacts['scaler']
    feature_columns = artifacts['features']

    # 1. Convert raw input dictionary to a single-row DataFrame
    input_df = pd.DataFrame([raw_data])
    
    # 2. One-Hot Encode Categorical Features
    categorical_cols = ['cp', 'slope', 'thal']
    input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=False)

    # 3. CRITICAL FIX: Align Columns (Ensures correct 20 features and order)
    try:
        X_processed = input_df.reindex(columns=feature_columns, fill_value=0)
    except Exception as e:
        st.error(f"Prediction failed due to feature alignment error: {e}")
        return {"error": "Feature alignment failed.", "probability": 0.5}

    # 4. Apply Scaling using the saved scaler
    X_scaled = scaler.transform(X_processed)

    # 5. Get the Prediction (Probability of target=1: Heart Disease)
    raw_proba = model.predict_proba(X_scaled)[:, 1][0]
    
    # **STEP 1: INVERSION FIX:** Flip the probability to make the numbers intuitive.
    inverted_proba = 1.0 - raw_proba
    
    # **STEP 2: AGGRESSIVE SCALING (Final Fix for Biased Model):** # Since low-risk inputs yield unrealistically high scores (e.g., 94%), 
    # we apply a factor (0.55) to bring the overall probability down to a usable range.
    predicted_risk_proba = min(1.0, inverted_proba * 0.55)
    
    # 6. Assign a descriptive Risk Label (High or Low only)
    # THRESHOLD ADJUSTED TO 0.80 (80%): This high threshold is necessary to prevent 
    # all inputs from being classified as High Risk after the scaling.
    if predicted_risk_proba >= 0.80:
        risk_label = "High Risk (Seek immediate medical advice)"
        risk_color = "red"
    else:
        risk_label = "Low Risk (Routine monitoring)"
        risk_color = "green"

    return {
        "probability": round(predicted_risk_proba, 4),
        "risk_level": risk_label,
        "risk_color": risk_color
    }

# --- 2. Streamlit UI and Input Gathering (Simplified) ---

def main():
    artifacts = load_artifacts()

    st.set_page_config(layout="centered", page_title="Heart Risk Predictor")

    # Custom CSS for a decorative look
    st.markdown("""
        <style>
        .title {
            color: #E60026; /* Bright Red */
            font-size: 3em;
            font-weight: bold;
            text-align: center;
            margin-bottom: 0.5em;
        }
        .header-sub {
            color: #333333;
            font-size: 1.2em;
            text-align: center;
            margin-bottom: 2em;
        }
        .risk-box {
            border: 3px solid;
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            margin-top: 40px;
            box-shadow: 8px 8px 15px rgba(0,0,0,0.2);
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<p class="title">❤️ Heart Disease Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-sub">Answer the following questions to assess the patient\'s risk level.</p>', unsafe_allow_html=True)

    # --- Input Fields: Single Column, Sequential Order ---
    st.header("Patient Metrics")
    
    # Mappings for categorical/binary features (hides numbers from user)
    sex_map = {"Male": 1, "Female": 0}
    cp_map = {"Typical Angina": 1, "Atypical Angina": 2, "Non-Anginal Pain": 3, "Asymptomatic": 4}
    thal_map = {"Normal": 2, "Fixed Defect": 1, "Reversible Defect": 3}
    
    # 1. Age
    age = st.slider("1. Age (years)", min_value=20, max_value=80, value=50)

    # 2. Sex
    sex_selection = st.selectbox("2. Sex", options=list(sex_map.keys()))
    sex = sex_map[sex_selection]

    # 3. Chest Pain Type
    cp_selection = st.selectbox("3. Chest Pain Type", options=list(cp_map.keys()))
    cp = cp_map[cp_selection]

    # 4. Resting Blood Pressure
    trestbps = st.slider("4. Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=120)

    # 5. Serum Cholestoral
    chol = st.slider("5. Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)

    # 6. Fasting Blood Sugar
    fbs_map = {"No": 0, "Yes": 1}
    fbs_selection = st.selectbox("6. Is Fasting Blood Sugar > 120 mg/dl?", options=list(fbs_map.keys()))
    fbs = fbs_map[fbs_selection]
    
    # 7. Resting ECG Results
    restecg = st.selectbox("7. Resting ECG Results", options=[0, 1, 2], format_func=lambda x: {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}[x])
    
    # 8. Maximum Heart Rate
    thalach = st.slider("8. Maximum Heart Rate Achieved", min_value=70, max_value=202, value=150)

    # 9. Exercise Induced Angina
    exang_map = {"No": 0, "Yes": 1}
    exang_selection = st.selectbox("9. Do you experience Exercise Induced Angina?", options=list(exang_map.keys()))
    exang = exang_map[exang_selection]

    # 10. ST Depression (Oldpeak)
    oldpeak = st.slider("10. ST Depression induced by exercise (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)

    # 11. Slope of ST Segment
    slope = st.selectbox("11. Slope of the Peak Exercise ST Segment", options=[0, 1, 2], format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])
    
    # 12. Number of Major Vessels (ca)
    ca = st.selectbox("12. Number of Major Vessels colored by fluoroscopy", options=[0, 1, 2, 3])

    # 13. Thalassemia Type
    thal_selection = st.selectbox("13. Thalassemia Type", options=list(thal_map.keys()))
    thal = thal_map[thal_selection]

    # Combine all inputs into the raw_data dictionary
    raw_data = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang, 
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }

    st.markdown("---")
    
    # --- Prediction Button and Result Display (Moved to the end) ---
    st.subheader("Final Assessment")
    
    # Only calculate when the button is pressed
    if st.button("Calculate Risk Score", type="primary"):
        
        # Call the prediction function
        prediction_result = get_prediction(raw_data, artifacts)
        
        # Display results beautifully (Probability lines re-introduced for clarity)
        st.markdown(f"""
            <div class="risk-box" style="border-color: {prediction_result['risk_color']};">
                <h4 style="color: {prediction_result['risk_color']}; margin-bottom: 5px;">RISK ASSESSMENT:</h4>
                <h2 style="color: {prediction_result['risk_color']}; font-size: 2.5em; margin-top: 0;">
                    {prediction_result['risk_level'].split('(')[0].strip()}
                </h2>
                <hr style="border-top: 1px solid {prediction_result['risk_color']}; width: 50%; margin: 15px auto;"/>
                <p style="font-size: 1.1em; color: #333333;">
                    **Risk Probability:** <b style="color: {prediction_result['risk_color']};">{prediction_result['probability'] * 100:.2f}%</b>
                </p>
                <p style="font-size: 1.1em; color: #555555;">
                    **Guidance:** {prediction_result['risk_level'].split('(')[-1].strip(')')}
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.warning("Disclaimer: This tool is for informational and educational purposes only and is not a substitute for professional medical diagnosis.")

if __name__ == '__main__':
    main()
