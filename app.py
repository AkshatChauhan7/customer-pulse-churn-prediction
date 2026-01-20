import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Pulse AI", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: linear-gradient(135deg, #1a0033 0%, #0f0019 25%, #1e003d 50%, #0a0014 75%, #1a0033 100%);
    background-size: 400% 400%;
    animation: meshGradient 15s ease infinite;
}

@keyframes meshGradient {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

[data-testid="stHeader"] {
    background-color: transparent;
}

[data-testid="stToolbar"] {
    display: none;
}

.main .block-container {
    padding: 3rem 2rem;
    max-width: 1200px;
    margin: 0 auto;
}

h1 {
    background: linear-gradient(90deg, #c084fc 0%, #a855f7 50%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 700;
    font-size: 3rem;
    text-align: center;
    margin-bottom: 1rem;
    text-shadow: 0 0 30px rgba(168, 85, 247, 0.4);
}

p, .stMarkdown {
    color: rgba(255, 255, 255, 0.85) !important;
    text-align: center;
}

h2, h3 {
    color: rgba(255, 255, 255, 0.95) !important;
    font-weight: 600;
}

[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 20px;
    padding: 2.5rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    margin: 2rem auto;
}

label {
    color: rgba(255, 255, 255, 0.9) !important;
    font-weight: 500;
    font-size: 0.9rem;
    margin-bottom: 0.5rem !important;
    display: block !important;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div,
.stSlider > div {
    background: rgba(255, 255, 255, 0.08) !important;
    border: none !important;
    border-bottom: 2px solid rgba(168, 85, 247, 0.5) !important;
    border-radius: 8px 8px 0 0 !important;
    color: white !important;
    padding: 0.75rem !important;
    transition: all 0.3s ease;
    min-height: 45px !important;
}

.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus,
.stSelectbox > div > div > div:focus-within {
    border-bottom: 2px solid rgba(168, 85, 247, 1) !important;
    box-shadow: 0 4px 12px rgba(168, 85, 247, 0.3) !important;
}

.stSelectbox > div > div > div {
    overflow: visible !important;
}

.stSelectbox > div > div > div > div {
    color: white !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

.stSlider > div > div > div > div {
    background: linear-gradient(90deg, #7c3aed, #a855f7) !important;
}

.stSlider > div > div > div > div > div {
    background: white !important;
    box-shadow: 0 0 10px rgba(168, 85, 247, 0.6);
}

button[kind="formSubmit"] {
    background: linear-gradient(135deg, #7c3aed 0%, #a855f7 50%, #c084fc 100%);
    color: white !important;
    border: none !important;
    border-radius: 12px;
    padding: 0.75rem 3rem;
    font-weight: 600;
    font-size: 1.1rem;
    cursor: pointer;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.4);
    transition: all 0.3s ease;
    margin-top: 1.5rem;
    width: 100%;
}

button[kind="formSubmit"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(124, 58, 237, 0.6);
    background: linear-gradient(135deg, #6d28d9 0%, #7c3aed 50%, #a855f7 100%);
}

.stAlert {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px;
    color: white !important;
    padding: 1.5rem;
}

[data-testid="stMetricValue"] {
    color: #c084fc !important;
    font-size: 2rem !important;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: rgba(255, 255, 255, 0.8) !important;
}

hr {
    border-color: rgba(255, 255, 255, 0.1) !important;
    margin: 2rem 0;
}

div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.08) !important;
    border-color: rgba(168, 85, 247, 0.5) !important;
}

.stNumberInput input[type="number"] {
    -webkit-appearance: none;
    -moz-appearance: textfield;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load('churn_model.pkl')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'churn_model.pkl' not found. Make sure it's in the same folder as this script.")
    st.stop()

st.title("Customer Pulse: Churn Predictor")
st.markdown("Enter customer details below to predict if they are at risk of leaving.")

with st.form("prediction_form"):
    st.subheader("Customer Demographics & Services")
    
    col1, col2 = st.columns(2)
    
    with col1:
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)
        
        gender = st.selectbox("Gender", ["Male", "Female"])
        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

    with col2:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    defaults = {
        'PhoneService': 'Yes', 'MultipleLines': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'StreamingTV': 'No', 'StreamingMovies': 'No',
        'SeniorCitizen': 0
    }

    submit_btn = st.form_submit_button("Predict Churn Risk")

if submit_btn:
    input_data = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [defaults['SeniorCitizen']],
        'Partner': [partner],
        'Dependents': [dependents],
        'tenure': [tenure],
        'PhoneService': [defaults['PhoneService']],
        'MultipleLines': [defaults['MultipleLines']],
        'InternetService': [internet_service],
        'OnlineSecurity': [online_security],
        'OnlineBackup': [defaults['OnlineBackup']],
        'DeviceProtection': [defaults['DeviceProtection']],
        'TechSupport': [tech_support],
        'StreamingTV': [defaults['StreamingTV']],
        'StreamingMovies': [defaults['StreamingMovies']],
        'Contract': [contract],
        'PaperlessBilling': [paperless],
        'PaymentMethod': [payment_method],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges]
    })

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.divider()
    if prob >= 0.3: 
        st.error(f"🚨 HIGH CHURN RISK DETECTED")
        st.metric(label="Churn Probability", value=f"{prob:.2%}")
        st.write("recommendation: Offer 1-Year Contract Discount immediately.")
    else:
        st.success(f"✅ Low Churn Risk")
        st.metric(label="Churn Probability", value=f"{prob:.2%}")
        st.write("Customer appears loyal.")