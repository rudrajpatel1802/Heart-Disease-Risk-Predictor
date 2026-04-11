import streamlit as st

# --- 1. UI Setup ---
st.set_page_config(layout="centered", page_title="Heart Risk Predictor (Rule-Based)")

st.markdown("""
    <style>
    .title {
        color: #E60026;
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

st.markdown('<p class="title">❤️ Heart Disease Risk Predictor sa</p>', unsafe_allow_html=True)
st.markdown('<p class="header-sub">Answer the following 10 questions to assess the patient\'s risk level based on health rules.</p>', unsafe_allow_html=True)

# --- Input Section ---
st.header("Patient Metrics")

# Mappings
sex_map = {"Male": 1, "Female": 0}
cp_map = {"Typical Angina": 1, "Atypical Angina": 2, "Non-Anginal Pain": 3, "Asymptomatic": 4}
fbs_map = {"No": 0, "Yes": 1}
exang_map = {"No": 0, "Yes": 1}
ecg_map = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
slope_map = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}

# Inputs
age = st.slider("1. Age (years)", min_value=20, max_value=80, value=50)
sex_selection = st.selectbox("2. Sex", options=list(sex_map.keys()))
sex = sex_map[sex_selection]
cp_selection = st.selectbox("3. Chest Pain Type", options=list(cp_map.keys()))
cp = cp_map[cp_selection]
trestbps = st.slider("4. Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=120)
chol = st.slider("5. Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
fbs_selection = st.selectbox("6. Is Fasting Blood Sugar > 120 mg/dl?", options=list(fbs_map.keys()))
fbs = fbs_map[fbs_selection]
restecg = st.selectbox("7. Resting ECG Results", options=list(ecg_map.keys()), format_func=lambda x: ecg_map[x])
thalach = st.slider("8. Maximum Heart Rate Achieved", min_value=70, max_value=202, value=150)
exang_selection = st.selectbox("9. Do you experience Exercise Induced Angina?", options=list(exang_map.keys()))
exang = exang_map[exang_selection]
oldpeak = st.slider("10. ST Depression induced by exercise (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)

# --- Risk Evaluation Logic ---
def evaluate_risk():
    high_risk_count = 0
    low_risk_count = 0
    reasons = []

    if age > 50:
        high_risk_count += 1
        reasons.append("Age > 50")
    else:
        low_risk_count += 1

    if sex == 1:
        high_risk_count += 1
        reasons.append("Male")
    else:
        low_risk_count += 1

    if cp_selection == "Asymptomatic":
        high_risk_count += 1
        reasons.append("Chest Pain: Asymptomatic")
    else:
        low_risk_count += 1

    if trestbps > 130:
        high_risk_count += 1
        reasons.append("High Blood Pressure")
    else:
        low_risk_count += 1

    if chol > 240:
        high_risk_count += 1
        reasons.append("High Cholesterol")
    else:
        low_risk_count += 1

    if fbs == 1:
        high_risk_count += 1
        reasons.append("High Fasting Blood Sugar")
    else:
        low_risk_count += 1

    if restecg in [1, 2]:
        high_risk_count += 1
        reasons.append("Abnormal ECG")
    else:
        low_risk_count += 1

    if thalach < 120:
        high_risk_count += 1
        reasons.append("Low Max Heart Rate")
    else:
        low_risk_count += 1

    if exang == 1:
        high_risk_count += 1
        reasons.append("Exercise-Induced Angina")
    else:
        low_risk_count += 1

    if oldpeak > 2.0:
        high_risk_count += 1
        reasons.append("High ST Depression")
    else:
        low_risk_count += 1

    if high_risk_count > low_risk_count:
        return "High Risk", high_risk_count, low_risk_count, reasons, "red"
    else:
        return "Low Risk", high_risk_count, low_risk_count, reasons, "green"

# --- Output Section ---
st.markdown("---")
st.subheader("Final Assessment")

if st.button("Calculate Risk Score", type="primary"):
    risk_label, high, low, reasons, color = evaluate_risk()
    
    st.markdown(f"""
        <div class="risk-box" style="border-color: {color};">
            <h4 style="color: {color}; margin-bottom: 5px;">RISK ASSESSMENT:</h4>
            <h2 style="color: {color}; font-size: 2.5em; margin-top: 0;">{risk_label}</h2>
            <hr style="border-top: 1px solid {color}; width: 50%; margin: 15px auto;"/>
            <p><b>High Risk Factors:</b> {high} | <b>Low Risk Factors:</b> {low}</p>
            <p style="font-size: 1.1em; color: #555555;"><b>Risk Reasons:</b> {', '.join(reasons)}</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.warning("Disclaimer: This tool is a simplified risk checker and not a medical diagnosis.")

