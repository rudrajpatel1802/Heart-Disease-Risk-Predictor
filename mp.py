import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, Any, Union, List

# --- 1. Rule-Based Prediction Logic (NO MODEL REQUIRED) ---
# NOTE: Removed MODEL_ARTIFACTS and load_artifacts function.

# Hard-coded threshold for classification
RISK_THRESHOLD = 5.0 

# The get_prediction function now accepts only raw_data and ignores artifacts
def get_prediction(raw_data: Dict[str, Union[int, float]], artifacts: Dict[str, Any] = None) -> Dict[str, Union[float, str]]:
    """
    Calculates a simple, hard-coded risk score based on inputs.
    Eliminates the need for model.pkl, scaling, and feature alignment.
    """
    score = 0.0
    
    # --- Scoring Rules (Based on clinical intuition for demonstration) ---
    
    # 1. Age (Major Risk Factor)
    if raw_data.get('age', 50) >= 65:
        score += 3.0
    elif raw_data.get('age', 50) >= 50:
        score += 1.5
        
    # 2. Chest Pain Type (CP) - Asymptomatic (4) is the highest risk in real data
    if raw_data.get('cp', 1) == 4: 
        score += 3.0
    elif raw_data.get('cp', 1) == 3: # Non-Anginal Pain
        score += 1.0
        
    # 3. Resting Blood Pressure (Trestbps)
    if raw_data.get('trestbps', 120) > 140:
        score += 1.5
    elif raw_data.get('trestbps', 120) > 120:
        score += 0.5
        
    # 4. Cholesterol (Chol)
    if raw_data.get('chol', 200) > 240:
        score += 1.0
        
    # 5. Max Heart Rate (Thalach) - Low rate (poor fitness) is a risk
    if raw_data.get('thalach', 150) < 120:
        score += 2.0
        
    # 6. Exercise Induced Angina (exang)
    if raw_data.get('exang', 0) == 1:
        score += 2.0
        
    # 7. Number of Major Vessels (ca)
    if raw_data.get('ca', 0) >= 2:
        score += 3.0
    elif raw_data.get('ca', 0) == 1:
        score += 1.0

    # 8. ST Depression (oldpeak)
    if raw_data.get('oldpeak', 1.0) >= 2.0:
        score += 1.5
    
    # --- Determine Prediction and Probability ---
    
    # Map the score to a probability for the UI (0.10 to 0.90)
    # Using 15.0 as an arbitrary max possible score for scaling
    base_probability = score / 15.0 
    
    # Adjust probability based on threshold crossing (ensuring clear high/low results)
    if score >= RISK_THRESHOLD:
        predicted_risk_proba = min(0.90, base_probability + 0.35)
        risk_label = "High Risk (Seek immediate medical advice)"
        risk_color = "red" 
    else:
        predicted_risk_proba = max(0.10, base_probability)
        risk_label = "Low Risk (Routine monitoring)"
        risk_color = "green"
        
    return {
        "score": score, # Return score for display/reference
        "probability": round(predicted_risk_proba, 4),
        "risk_level": risk_label,
        "risk_color": risk_color
    }

# --- 2. Streamlit UI and Input Gathering (Simplified) ---

def main():
    # --- ARTIFACTS LOADING REMOVED ---
    # No need to call load_artifacts() as we no longer need the model.

    st.set_page_config(layout="wide", page_title="Heart Risk Predictor")

    # Custom CSS for a decorative look (Adapted for the new wide layout and better colors)
    st.markdown("""
        <style>
        .title { color: #E60026; font-size: 3em; font-weight: bold; text-align: center; margin-bottom: 0.5em; }
        .header-sub { color: #333333; font-size: 1.2em; text-align: center; margin-bottom: 2em; }
        .risk-box {
            border: 3px solid;
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            margin-top: 40px;
            box-shadow: 8px 8px 15px rgba(0,0,0,0.2);
            height: 100%;
        }
        h2 { color: #118ab2; border-bottom: 2px solid #e0e0e0; padding-bottom: 5px; font-size: 1.8em; }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<p class="title">❤ Heart Disease Risk Predictor (Rule-Based Demo)</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-sub">This application uses a hard-coded scoring system for guaranteed, predictable results during demonstration.</p>', unsafe_allow_html=True)

    # --- Input Fields: Single Column, Sequential Order ---
    st.header("Patient Metrics")
    
    # Mappings for categorical/binary features
    sex_map = {"Male": 1, "Female": 0}
    # NOTE: cp_map uses values 1-4 for the UI, which aligns with standard documentation.
    cp_map = {"Typical Angina (1)": 1, "Atypical Angina (2)": 2, "Non-Anginal Pain (3)": 3, "Asymptomatic (4)": 4}
    thal_map = {"Normal (2)": 2, "Fixed Defect (1)": 1, "Reversible Defect (3)": 3}
    
    # Initialize raw data dictionary
    raw_data = {}
    
    # --- Input UI ---
    colA, colB, colC = st.columns(3)

    with colA:
        st.subheader("Demographics")
        raw_data['age'] = st.slider("1. Age (years)", min_value=20, max_value=80, value=50)
        sex_selection = st.selectbox("2. Sex", options=list(sex_map.keys()))
        raw_data['sex'] = sex_map[sex_selection]
        
        st.subheader("Blood Pressure")
        raw_data['trestbps'] = st.slider("4. Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=120)

    with colB:
        st.subheader("Symptoms & ECG")
        cp_selection = st.selectbox("3. Chest Pain Type", options=list(cp_map.keys()))
        raw_data['cp'] = cp_map[cp_selection]
        
        raw_data['restecg'] = st.selectbox("7. Resting ECG Results", options=[0, 1, 2], format_func=lambda x: {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}[x])
        
        exang_map = {"No": 0, "Yes": 1}
        exang_selection = st.selectbox("9. Exercise Induced Angina?", options=list(exang_map.keys()))
        raw_data['exang'] = exang_map[exang_selection]
        
        raw_data['slope'] = st.selectbox("11. Slope of the Peak Exercise ST Segment", options=[0, 1, 2], format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])
        
    with colC:
        st.subheader("Vessel Health")
        raw_data['chol'] = st.slider("5. Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
        
        fbs_map = {"No": 0, "Yes": 1}
        fbs_selection = st.selectbox("6. Fasting Blood Sugar > 120 mg/dl?", options=list(fbs_map.keys()))
        raw_data['fbs'] = fbs_map[fbs_selection]
        
        raw_data['thalach'] = st.slider("8. Maximum Heart Rate Achieved", min_value=70, max_value=202, value=150)
        
        raw_data['oldpeak'] = st.slider("10. ST Depression (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)

        raw_data['ca'] = st.selectbox("12. Number of Major Vessels (ca)", options=[0, 1, 2, 3])
        
        thal_selection = st.selectbox("13. Thalassemia Type", options=list(thal_map.keys()))
        raw_data['thal'] = thal_map[thal_selection]
        
    st.markdown("---")
    
    # --- Prediction Button and Result Display ---
    st.subheader("Final Assessment")
    
    if st.button("Calculate Risk Score", type="primary"):
        
        # Call the rule-based function (NO ML MODEL USED)
        prediction_result = get_prediction(raw_data)
        
        # Display results
        col_score, col_result = st.columns([1, 2])
        
        with col_score:
            st.metric(
                label="Calculated Score", 
                value=f"{prediction_result['score']:.1f}",
                delta=f"(Threshold: {RISK_THRESHOLD:.1f})"
            )
        
        with col_result:
            st.markdown(f"""
                <div class="risk-box" style="border-color: {prediction_result['risk_color']};">
                    <h4 style="color: {prediction_result['risk_color']}; margin-bottom: 5px;">RISK ASSESSMENT:</h4>
                    <h2 style="color: {prediction_result['risk_color']}; font-size: 2.5em; margin-top: 0;">
                        {prediction_result['risk_level'].split('(')[0].strip()}
                    </h2>
                    <hr style="border-top: 1px solid {prediction_result['risk_color']}; width: 50%; margin: 15px auto;"/>
                    <p style="font-size: 1.1em; color: #333333;">
                        *Risk Probability:* <b style="color: {prediction_result['risk_color']};">{prediction_result['probability'] * 100:.2f}%</b>
                    </p>
                    <p style="font-size: 1.1em; color: #555555;">
                        *Guidance:* {prediction_result['risk_level'].split('(')[-1].strip(')')}
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
        st.warning("⚠ *Disclaimer:* This application runs purely on hard-coded rules for demonstration and is NOT a substitute for a professional medical diagnosis.", icon="🚫")

if __name__ == '_main_':
    # Need to handle numpy import issue in Streamlit environment if running locally, 
    # but since this is rule-based, we can directly call main.
    main()