import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# Set page aesthetic config
st.set_page_config(page_title="Churn Predictor Pro", page_icon="📉", layout="wide")

# Modern styling config
st.markdown("""
<style>
    .main {background-color: #0e1117;}
    h1 {color: #f72585;}
    .css-1d391kg {background-color: #1e1e1e;}
    .stButton>button {
        background-color: #4361ee;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {background-color: #3f37c9;}
    .metric-container {
        background-color: #1a1a2e;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .high-risk {color: #e63946; font-size: 24px; font-weight: bold;}
    .low-risk {color: #2a9d8f; font-size: 24px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# Load pre-trained model pipeline and feature names
@st.cache_resource
def load_model():
    if not os.path.exists('xgboost_churn_pipeline.joblib') or not os.path.exists('feature_names.joblib'):
        return None, None
    model = joblib.load('xgboost_churn_pipeline.joblib')
    feature_names = joblib.load('feature_names.joblib')
    return model, feature_names

st.title("Enterprise Customer Churn Prediction")
st.markdown("Leveraging Advanced **XGBoost Classifier** with **SMOTE** techniques and **SHAP explanations** to predict churn risk dynamically.")

model_pipeline, feature_names = load_model()

if model_pipeline is None:
    st.error("Model file not found! Please open a terminal, navigate to the `churn_prediction` directory, and run `python train.py` to generate the ML models.")
    st.stop()

# Extract the parts of the pipeline for SHAP
preprocessor = model_pipeline.named_steps['preprocessor']
classifier = model_pipeline.named_steps['classifier']

st.sidebar.header("Customer Profile Input")

# Dictionary to hold user input for creating a single inference row
def user_input_features():
    st.sidebar.subheader("Demographics")
    gender = st.sidebar.selectbox('Gender', ['Male', 'Female'])
    senior_citizen = st.sidebar.selectbox('Senior Citizen', [0, 1])
    partner = st.sidebar.selectbox('Partner', ['Yes', 'No'])
    dependents = st.sidebar.selectbox('Dependents', ['Yes', 'No'])

    st.sidebar.subheader("Account Metadata")
    tenure = st.sidebar.slider('Tenure (months)', 0, 72, 12, help="How many months has the customer been with the company")
    contract = st.sidebar.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
    paperless_billing = st.sidebar.selectbox('Paperless Billing', ['Yes', 'No'])
    payment_method = st.sidebar.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    monthly_charges = st.sidebar.slider('Monthly Charges ($)', 18.0, 120.0, 50.0)
    total_charges = st.sidebar.number_input('Total Charges Accumulated ($)', min_value=18.0, max_value=9000.0, value=max(18.0, float(tenure * monthly_charges)))

    st.sidebar.subheader("Subscribed Services")
    phone_service = st.sidebar.selectbox('Phone Service', ['Yes', 'No'])
    multiple_lines = st.sidebar.selectbox('Multiple Lines', ['Yes', 'No'])
    internet_service = st.sidebar.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    online_security = st.sidebar.selectbox('Online Security', ['Yes', 'No'])
    online_backup = st.sidebar.selectbox('Online Backup', ['Yes', 'No'])
    device_protection = st.sidebar.selectbox('Device Protection', ['Yes', 'No'])
    tech_support = st.sidebar.selectbox('Tech Support', ['Yes', 'No'])
    streaming_tv = st.sidebar.selectbox('Streaming TV', ['Yes', 'No'])
    streaming_movies = st.sidebar.selectbox('Streaming Movies', ['Yes', 'No'])

    data = {
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Selected Features")
    st.dataframe(input_df.T, use_container_width=True)

# Make Prediction
st.markdown("---")
if st.button("Calculate Churn Probability & Provide Insights", use_container_width=True):
    with st.spinner("Executing XGBoost Inference and generating SHAP values..."):
        # Preprocess input specifically for the classifier layer (for SHAP)
        X_transformed = preprocessor.transform(input_df)
        
        # Predict using the full pipeline
        prediction = model_pipeline.predict(input_df)
        prediction_proba = model_pipeline.predict_proba(input_df)[0][1]
        
        res_col, plot_col = st.columns([1, 2])

        # Display Prediction Results
        with res_col:
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            st.subheader("Classification Outcome")
            if prediction[0] == 1:
                 st.markdown(f'<p class="high-risk">High Risk of Churn!<br>{prediction_proba:.2%}</p>', unsafe_allow_html=True)
                 st.warning("Immediate intervention recommended. Consider evaluating 'Month-to-month' contract status or current pricing.")
            else:
                 st.markdown(f'<p class="low-risk">Low Risk of Churn<br>{prediction_proba:.2%}</p>', unsafe_allow_html=True)
                 st.success("Customer is currently stable.")
            st.markdown('</div>', unsafe_allow_html=True)
                 
        # SHAP Interpretability
        with plot_col:
            st.subheader("Explainability Matrix (SHAP Waterfall Plot)")
            st.write("Visualizes exactly how specific features pushed the model's output from the base value to the final prediction.")
            
            # Use SHAP TreeExplainer for the underlying XGBoost model
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_transformed)
            
            # Generate waterfall plot
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor('#0e1117')
            ax.set_facecolor('#0e1117')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.tick_params(colors='white')
            
            # Create Explanation object for correct API structure
            base_value = explainer.expected_value
            if isinstance(base_value, list) or isinstance(base_value, np.ndarray):
                base_value = base_value[-1] # Target positive class
            
            # In cases where shap returns a list of arrays (e.g. multiclass / older versions), grab class 1
            sh_val = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

            explanation = shap.Explanation(values=sh_val, 
                                          base_values=base_value, 
                                          data=X_transformed[0], 
                                          feature_names=feature_names)
            
            # Plot the waterfall explicitly passing max_display for visual clarity
            shap.plots.waterfall(explanation, max_display=10, show=False)
            
            st.pyplot(fig)
