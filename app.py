import os
import subprocess
import sys
import json

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from fpdf import FPDF
import base64

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

def set_bg_hack(main_bg):
    # set bg name
    main_bg_ext = main_bg.split('.')[-1]
    st.markdown(
         f"""
         <style>
         .stApp {{
             background: url(data:image/{main_bg_ext};base64,{base64.b64encode(open(main_bg, "rb").read()).decode()});
             background-size: cover;
             background-position: center;
             background-attachment: fixed;
         }}
         /* Make main content area semi-transparent to ensure text readability */
         .block-container {{
             background-color: rgba(255, 255, 255, 0.05);
             backdrop-filter: blur(5px);
             padding: 2rem !important;
             border-radius: 15px;
             margin-top: 2rem;
             box-shadow: 0 4px 15px rgba(0,0,0,0.1);
         }}
         /* Hide default header background */
         header[data-testid="stHeader"] {{
             background: transparent !important;
         }}
         </style>
         """,
         unsafe_allow_html=True
     )

# Determine which background to show
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    
bg_image = 'assets/farm_background.png' if st.session_state.logged_in else 'assets/login_background.jpg'

# Call the function
try:
    set_bg_hack(bg_image)
except FileNotFoundError:
    pass

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
        text-align: center;
        margin-top: 2rem;
    }
    .prediction-text {
        font-size: 2rem;
        color: #1b5e20;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    base_dir = os.path.dirname(__file__)
    rf_path = os.path.join(base_dir, 'models', 'random_forest_model.pkl')
    metrics_path = os.path.join(base_dir, 'models', 'metrics.json')

    rf_model = joblib.load(rf_path)

    try:
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
    except FileNotFoundError:
        metrics = {"Random Forest": 0.9932, "Gradient Boosting": 0.9818}

    return rf_model, metrics

def create_pdf_report(n, p, k, ph, temp, hum, rain, pred, model_choice, accuracy, season):
    # Determine seasonal limits
    if season == "Summer":
        t_min, t_max = 25, 45
        h_min, h_max = 20, 60
        r_min, r_max = 0, 100
    elif season == "Winter":
        t_min, t_max = 0, 25
        h_min, h_max = 20, 70
        r_min, r_max = 0, 50
    elif season == "Autumn":
        t_min, t_max = 15, 30
        h_min, h_max = 40, 70
        r_min, r_max = 50, 150
    else: # Rainy
        t_min, t_max = 20, 35
        h_min, h_max = 60, 100
        r_min, r_max = 100, 400

    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="Crop Recommendation Report", ln=1, align='C')
    pdf.ln(10)
    
    # Prediction
    pdf.set_font("Arial", 'B', 14)
    # Using RGB text color 27, 94, 32 for dark green
    pdf.set_text_color(27, 94, 32)
    pdf.cell(0, 10, txt=f"Recommended Crop: {str(pred).capitalize()}", ln=1)
    
    pdf.set_font("Arial", size=12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, txt=f"Model Used: {model_choice} (Accuracy: {accuracy*100:.2f}%)", ln=1)
    pdf.ln(5)

    # Reason
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", 'I', 11)
    reason_txt = f"Reason: The soil nutrients and environmental conditions align well with the {season} season requirements for {str(pred).capitalize()}."
    pdf.multi_cell(0, 10, txt=reason_txt)
    pdf.ln(5)
    
    # Soil Data
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, txt="Soil Nutrients", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, txt=f"- Nitrogen (N): {n} (Min: 0.0, Max: 150.0)", ln=1)
    pdf.cell(0, 10, txt=f"- Phosphorous (P): {p} (Min: 0.0, Max: 150.0)", ln=1)
    pdf.cell(0, 10, txt=f"- Potassium (K): {k} (Min: 0.0, Max: 250.0)", ln=1)
    pdf.cell(0, 10, txt=f"- pH Level: {ph} (Min: 0.0, Max: 14.0)", ln=1)
    pdf.ln(5)
    
    # Env Data
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, txt=f"Environmental Factors ({season} Limits)", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, txt=f"- Temperature: {temp} C (Min: {t_min}, Max: {t_max})", ln=1)
    pdf.cell(0, 10, txt=f"- Humidity: {hum} % (Min: {h_min}, Max: {h_max})", ln=1)
    pdf.cell(0, 10, txt=f"- Rainfall: {rain} mm (Min: {r_min}, Max: {r_max})", ln=1)
    
    return pdf.output(dest='S').encode('latin-1')


def load_users():
    base_dir = os.path.dirname(__file__)
    users_file = os.path.join(base_dir, 'users.json')
    if not os.path.exists(users_file):
        # Default user if file doesn't exist
        return {"Parikshith": "ML@123"}
    with open(users_file, 'r') as f:
        return json.load(f)

def save_users(users):
    base_dir = os.path.dirname(__file__)
    users_file = os.path.join(base_dir, 'users.json')
    with open(users_file, 'w') as f:
        json.dump(users, f)

def init_session_state():
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

def login_page():
    # Inject specific CSS to make login page text readable on dark background
    st.markdown("""
    <style>
        .main-header {
            color: #ffffff !important;
            text-shadow: 2px 2px 6px rgba(0,0,0,0.8);
            text-align: center;
        }
        .main-title {
            color: #ffffff !important;
            font-size: 3.5rem;
            text-shadow: 2px 2px 8px rgba(0,0,0,0.9);
            text-align: center;
            margin-bottom: 2rem;
            font-weight: bold;
        }
        div[data-testid="stForm"] {
            background-color: rgba(0, 0, 0, 0.55) !important;
            padding: 2rem;
            border-radius: 15px;
            border: 1px solid rgba(255,255,255,0.15);
            backdrop-filter: blur(10px);
        }
        /* Make form text white */
        div[data-testid="stForm"] p, div[data-testid="stForm"] label, div[data-testid="stForm"] h2, div[data-testid="stForm"] h3 {
            color: #ffffff !important;
            text-shadow: 1px 1px 3px rgba(0,0,0,0.8);
        }
        /* Make primary buttons more vibrant and visible */
        button[kind="primary"] {
            background-color: #4caf50 !important;
            color: white !important;
            font-weight: bold !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.5rem 1rem !important;
            transition: all 0.3s ease !important;
            opacity: 1 !important;
        }
        button[kind="primary"]:hover {
            background-color: #45a049 !important;
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.4) !important;
            transform: translateY(-2px) !important;
        }
        /* Make secondary buttons look like text links (removing boxes) */
        div[data-testid="stForm"] button:not([kind="primary"]):not([kind="primaryFormSubmit"]) {
            background-color: transparent !important;
            background: none !important;
            border: none !important;
            color: #ffffff !important;
            text-decoration: underline !important;
            box-shadow: none !important;
            font-weight: normal !important;
            padding: 0.5rem 0 !important;
            margin-top: 5px !important;
        }
        div[data-testid="stForm"] button:not([kind="primary"]):not([kind="primaryFormSubmit"]):hover {
            color: #4caf50 !important;
            background-color: transparent !important;
            background: none !important;
            border: none !important;
            transform: none !important;
        }
        div[data-testid="stForm"] button:not([kind="primary"]):not([kind="primaryFormSubmit"]):focus {
            outline: none !important;
            box-shadow: none !important;
            color: #4caf50 !important;
            background: none !important;
            border: none !important;
        }
    </style>
    """, unsafe_allow_html=True)

    # State initialization for registration view
    if 'show_registration' not in st.session_state:
        st.session_state.show_registration = False

    if st.session_state.show_registration:
        st.markdown("<h1 class='main-title'>🌱 New User Registration</h1>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1.5, 1])
        with col2:
            users = load_users()
            with st.form("signup_form"):
                st.subheader("Create a new account")
                new_username = st.text_input("Choose a Username")
                new_password = st.text_input("Choose a Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                signup_button = st.form_submit_button("Register Now", type="primary", use_container_width=True)
                back_button = st.form_submit_button("Already have an account? Login here", type="secondary", use_container_width=True)

                if back_button:
                    st.session_state.show_registration = False
                    st.rerun()
                elif signup_button:
                    if not new_username or not new_password:
                        st.error("Username and password cannot be empty.")
                    elif new_username in users:
                        st.error("Username already exists! Please choose another one.")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match!")
                    else:
                        users[new_username] = new_password
                        save_users(users)
                        st.success("Account created successfully! Click 'Back to Login' to sign in.")
    else:
        # Middle Title
        st.markdown("<h1 class='main-title'>🌱 Crop Recommendation System</h1>", unsafe_allow_html=True)
        
        # Center the login form
        col1, col2, col3 = st.columns([1, 1.5, 1])
        with col2:
            users = load_users()
            with st.form("login_form"):
                st.subheader("Sign In")
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit_button = st.form_submit_button("Login", type="primary", use_container_width=True)
                register_button = st.form_submit_button("Don't have an account? Register Now", type="secondary", use_container_width=True)
                
                if register_button:
                    st.session_state.show_registration = True
                    st.rerun()
                elif submit_button:
                    if not username or not password:
                        st.error("Please enter both username and password.")
                    elif username in users and users[username] == password:
                        st.session_state.logged_in = True
                        st.rerun()
                    else:
                        st.error("Invalid username or password")

def show_main_app():
    st.markdown("<h1 class='main-header'>🌱 Crop Recommendation System</h1>", unsafe_allow_html=True)
    st.markdown("Enter the soil and environmental parameters below to get the best crop recommendation for your farm.")
    
    # Load Models
    try:
        rf_model, metrics = load_models()
    except Exception:
        st.error("Models not found or incompatible! Please ensure you have run the training script first.")
        return

    # Sidebar Logout
    st.sidebar.header("Account")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()
        
    st.sidebar.divider()

    # Use Random Forest as it provides the highest accuracy
    model_choice = "Random Forest"
    selected_model = rf_model 
    model_accuracy = metrics.get(f"{model_choice} Accuracy", metrics.get(model_choice, 0.0))
    
    # Input Layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Soil Nutrients")
        n = st.number_input("Nitrogen (N) Content Ratio", min_value=0.0, max_value=150.0, value=90.0, step=1.0)
        p = st.number_input("Phosphorous (P) Content Ratio", min_value=0.0, max_value=150.0, value=42.0, step=1.0)
        k = st.number_input("Potassium (K) Content Ratio", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
        ph = st.number_input("Soil pH Value", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
        
    with col2:
        st.subheader("Environmental Factors")
        season = st.selectbox("Season", ["Summer", "Winter", "Autumn", "Rainy"])
        temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=20.8, step=0.1)
        humidity = st.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=400.0, value=202.9, step=1.0)
        
    # Predict Button
    if st.button("Predict Optimal Crop", use_container_width=True, type="primary"):
        # Validate inputs based on season
        valid = True
        error_msg = ""
        
        if season == "Summer":
            if not (25 <= temperature <= 45):
                valid, error_msg = False, "Summer temperature should be between 25°C and 45°C."
            elif not (20 <= humidity <= 60):
                valid, error_msg = False, "Summer humidity should be between 20% and 60%."
            elif not (0 <= rainfall <= 100):
                valid, error_msg = False, "Summer rainfall should be between 0mm and 100mm."
        elif season == "Winter":
            if not (0 <= temperature <= 25):
                valid, error_msg = False, "Winter temperature should be between 0°C and 25°C."
            elif not (20 <= humidity <= 70):
                valid, error_msg = False, "Winter humidity should be between 20% and 70%."
            elif not (0 <= rainfall <= 50):
                valid, error_msg = False, "Winter rainfall should be between 0mm and 50mm."
        elif season == "Autumn":
            if not (15 <= temperature <= 30):
                valid, error_msg = False, "Autumn temperature should be between 15°C and 30°C."
            elif not (40 <= humidity <= 70):
                valid, error_msg = False, "Autumn humidity should be between 40% and 70%."
            elif not (50 <= rainfall <= 150):
                valid, error_msg = False, "Autumn rainfall should be between 50mm and 150mm."
        elif season == "Rainy":
            if not (20 <= temperature <= 35):
                valid, error_msg = False, "Rainy season temperature should be between 20°C and 35°C."
            elif not (60 <= humidity <= 100):
                valid, error_msg = False, "Rainy season humidity should be between 60% and 100%."
            elif not (100 <= rainfall <= 400):
                valid, error_msg = False, "Rainy season rainfall should be between 100mm and 400mm."
        
        if not valid:
            st.error(f"Validation Error: {error_msg}")
        else:
            input_data = np.array([[n, p, k, temperature, humidity, ph, rainfall]])
            prediction = selected_model.predict(input_data)[0]
            
            st.markdown(f"""
            <div class="prediction-box">
                <h3>Based on the provided metrics, the recommended crop is:</h3>
                <div class="prediction-text">{str(prediction).capitalize()} 🌾</div>
                <p style="margin-top: 10px; color: #666;">Model Used: {model_choice} (Accuracy: {model_accuracy*100:.2f}%)</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            pdf_data = create_pdf_report(n, p, k, ph, temperature, humidity, rainfall, prediction, model_choice, model_accuracy, season)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_data,
                file_name=f"Crop_Recommendation_Report.pdf",
                mime="application/pdf"
            )

def main():
    init_session_state()
    if not st.session_state.logged_in:
        login_page()
    else:
        show_main_app()

if __name__ == '__main__':
    main()
