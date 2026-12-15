import streamlit as st
import pandas as pd
import joblib

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Stroke Risk Predictor | Rahul",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 2. Custom CSS Styling (Theme-Adaptive)
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #b91c1c 0%, #7f1d1d 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        color: #fecaca;
    }
    .result-card-high {
        background-color: rgba(220, 38, 38, 0.12);
        border-left: 6px solid #dc2626;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .result-card-low {
        background-color: rgba(22, 163, 74, 0.12);
        border-left: 6px solid #16a34a;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    div.stButton > button[kind="primary"] {
        background-color: #b91c1c;
        border-color: #b91c1c;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #991b1b;
        border-color: #991b1b;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Cached Model & Asset Loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    expected_columns = joblib.load("columns.pkl")
    return model, scaler, expected_columns

try:
    model, scaler, expected_columns = load_assets()
except FileNotFoundError as e:
    st.error(f"Missing required model file: `{e.filename}`. Please ensure `KNN_heart.pkl`, `scaler.pkl`, and `columns.pkl` are in the app directory.")
    st.stop()

# -----------------------------------------------------------------------------
# 4. Sidebar (Info & Clinical Reference)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🫀 Clinical Guide")
    st.markdown("Built with a **K-Nearest Neighbors (KNN)** classification model to estimate cardiovascular risk based on standard clinical parameters.")
    
    st.divider()
    
    with st.expander("📖 Parameter Glossary", expanded=False):
        st.markdown("""
        - **Chest Pain Types:**
          - **TA:** Typical Angina
          - **ATA:** Atypical Angina
          - **NAP:** Non-Anginal Pain
          - **ASY:** Asymptomatic
        - **Resting ECG:**
          - **Normal:** Normal ECG
          - **ST:** ST-T wave abnormality
          - **LVH:** Left ventricular hypertrophy
        - **Oldpeak:** ST depression induced by exercise relative to rest.
        - **ST Slope:** Slope of the peak exercise ST segment.
        """)
    
    st.divider()
    st.caption("⚠️ **Medical Disclaimer:** This application is for educational and screening purposes only. It is not a substitute for professional medical diagnosis or treatment.")
    st.markdown("---")
    st.markdown("**Developed by:** Rahul Maske")

# -----------------------------------------------------------------------------
# 5. Header Banner
# -----------------------------------------------------------------------------
st.markdown("""
    <div class="main-header">
        <h1>Heart Stroke Risk Predictor</h1>
        <p>Enter patient demographics, vitals, and ECG readings below for an instant ML-powered risk assessment.</p>
    </div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 6. Structured Input Form
# -----------------------------------------------------------------------------
# Human-readable label mappings (preserves exact model feature encoding)
SEX_MAP = {"Male": "M", "Female": "F"}
CHEST_PAIN_MAP = {
    "Atypical Angina (ATA)": "ATA",
    "Non-Anginal Pain (NAP)": "NAP",
    "Typical Angina (TA)": "TA",
    "Asymptomatic (ASY)": "ASY"
}
FASTING_BS_MAP = {"No (≤ 120 mg/dL)": 0, "Yes (> 120 mg/dL)": 1}
ECG_MAP = {
    "Normal": "Normal",
    "ST-T Wave Abnormality (ST)": "ST",
    "Left Ventricular Hypertrophy (LVH)": "LVH"
}
ANGINA_MAP = {"No": "N", "Yes": "Y"}
SLOPE_MAP = {"Upsloping (Up)": "Up", "Flat": "Flat", "Downsloping (Down)": "Down"}

with st.form("prediction_form"):
    col1, col2 = st.columns(2, gap="large")

    # Left Column: Demographics & Vitals
    with col1:
        with st.container(border=True):
            st.subheader("👤 Patient Profile & Vitals")
            age = st.slider("Age (Years)", 18, 100, 40)
            sex_label = st.selectbox("Sex", list(SEX_MAP.keys()))
            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80, max_value=200, value=120,
                help="Normal resting blood pressure is typically around 120/80 mm Hg."
            )
            cholesterol = st.number_input(
                "Serum Cholesterol (mg/dL)",
                min_value=100, max_value=600, value=200,
                help="Desirable total cholesterol is generally under 200 mg/dL."
            )
            fasting_bs_label = st.selectbox(
                "Fasting Blood Sugar",
                list(FASTING_BS_MAP.keys())
            )

    # Right Column: Cardiac & Exercise Metrics
    with col2:
        with st.container(border=True):
            st.subheader("📈 Cardiac & Exercise Metrics")
            chest_pain_label = st.selectbox("Chest Pain Type", list(CHEST_PAIN_MAP.keys()))
            resting_ecg_label = st.selectbox("Resting ECG Results", list(ECG_MAP.keys()))
            max_hr = st.slider(
                "Maximum Heart Rate Achieved (bpm)",
                60, 220, 150
            )
            exercise_angina_label = st.selectbox(
                "Exercise-Induced Angina",
                list(ANGINA_MAP.keys())
            )
            oldpeak = st.slider(
                "Oldpeak (ST Depression)",
                0.0, 6.0, 1.0, step=0.1,
                help="ST depression induced by exercise relative to rest."
            )
            st_slope_label = st.selectbox("ST Slope", list(SLOPE_MAP.keys()))

    st.markdown("")
    submitted = st.form_submit_button("🔍 Analyze Heart Risk", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# 7. Prediction Pipeline & Results Dashboard
# -----------------------------------------------------------------------------
if submitted:
    # Map labels back to model's expected raw values
    sex = SEX_MAP[sex_label]
    chest_pain = CHEST_PAIN_MAP[chest_pain_label]
    fasting_bs = FASTING_BS_MAP[fasting_bs_label]
    resting_ecg = ECG_MAP[resting_ecg_label]
    exercise_angina = ANGINA_MAP[exercise_angina_label]
    st_slope = SLOPE_MAP[st_slope_label]

    # Build raw input dictionary
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        f'Sex_{sex}': 1,
        f'ChestPainType_{chest_pain}': 1,
        f'RestingECG_{resting_ecg}': 1,
        f'ExerciseAngina_{exercise_angina}': 1,
        f'ST_Slope_{st_slope}': 1
    }

    # Align DataFrame columns with expected training schema
    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]

    # Scale and predict
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    # Calculate probability if supported by the model
    risk_prob = None
    if hasattr(model, "predict_proba"):
        risk_prob = model.predict_proba(scaled_input)[0][1] * 100

    st.divider()
    st.subheader("📋 Assessment Results")

    # Quick Vitals Summary Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Age", f"{age} yrs")
    m2.metric("Resting BP", f"{resting_bp} mm Hg")
    m3.metric("Cholesterol", f"{cholesterol} mg/dL")
    m4.metric("Max Heart Rate", f"{max_hr} bpm")

    # Risk Verdict Card
    if prediction == 1:
        prob_text = f"**Estimated Risk Probability:** {risk_prob:.1f}%" if risk_prob is not None else ""
        st.markdown(f"""
            <div class="result-card-high">
                <h3 style="margin-top:0; color:#dc2626;">⚠️ High Risk of Heart Disease Detected</h3>
                <p style="margin-bottom:0.5rem;">{prob_text}</p>
                <p style="margin-bottom:0;">The provided clinical indicators align with a higher cardiovascular risk profile. Please consult a qualified cardiologist or healthcare provider for a comprehensive evaluation.</p>
            </div>
        """, unsafe_allow_html=True)
        if risk_prob is not None:
            st.progress(int(risk_prob), text=f"Risk Score: {risk_prob:.1f}%")
    else:
        prob_text = f"**Estimated Risk Probability:** {risk_prob:.1f}%" if risk_prob is not None else ""
        st.markdown(f"""
            <div class="result-card-low">
                <h3 style="margin-top:0; color:#16a34a;">✅ Low Risk of Heart Disease</h3>
                <p style="margin-bottom:0.5rem;">{prob_text}</p>
                <p style="margin-bottom:0;">The provided clinical indicators suggest a lower cardiovascular risk profile. Continue maintaining a heart-healthy lifestyle and routine medical checkups.</p>
            </div>
        """, unsafe_allow_html=True)
        if risk_prob is not None:
            st.progress(int(risk_prob), text=f"Risk Score: {risk_prob:.1f}%")