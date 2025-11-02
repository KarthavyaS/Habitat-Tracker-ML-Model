import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. Define Feature Names (CRUCIAL: MUST match training data column names) ---
FEATURE_NAMES = ['Avg Temp', 'Total Rainfall', 'Avg Humidity', 'Drought Index']

# --- 2. Load the Model and Scaler ---
# Using the try/except block ensures the app displays an error message instead of a blank screen
try:
    model = joblib.load('random_forest_model.pkl')
    scaler = joblib.load('scaler_object.pkl')
except FileNotFoundError:
    st.error("FATAL ERROR: Model or Scaler files not found. Ensure 'random_forest_model.pkl' and 'scaler_object.pkl' are in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"FATAL ERROR during model loading: {e}. Check dependencies (joblib, scikit-learn).")
    st.stop()

# --- 3. Configuration and Header ---
st.set_page_config(
    page_title="Eco Habitat Health Tracker",
    layout="wide",
    initial_sidebar_state="auto"
)

st.title("🌳 Eco Habitat Health Tracker")
st.markdown("Predict the health status of a local ecosystem based on recent weather inputs using a trained ML model.")
st.write("---")

# --- 4. User Input Form ---
st.header("Enter Habitat Weather Data")

# Using st.columns for a cleaner layout
col1, col2 = st.columns(2)

# Collect inputs
with col1:
    temp = st.number_input("1. Average Temperature (°C, Last 7 Days):", 
                           min_value=-20.0, max_value=50.0, value=25.0, step=0.1)

    rainfall = st.number_input("2. Total Rainfall (mm, Last 30 Days):", 
                               min_value=0.0, max_value=1000.0, value=150.0, step=1.0)

with col2:
    humidity = st.slider("3. Average Humidity (Last 7 Days, %):", 
                         min_value=0, max_value=100, value=75, step=1)

    drought_index = st.number_input("4. Drought Index (e.g., SPI value, -5.0 to 5.0):", 
                                    min_value=-5.0, max_value=5.0, value=0.5, step=0.1)

st.write("---")

# --- 5. Prediction Logic ---
if st.button("Analyze Habitat Health", type="primary"):
    
    # 5a. Create DataFrame for input (Using the defined FEATURE_NAMES list)
    input_data = pd.DataFrame([[temp, rainfall, humidity, drought_index]], 
                              columns=FEATURE_NAMES)

    # 5b. Scale the input data using the loaded scaler
    try:
        scaled_input = scaler.transform(input_data)
    except ValueError as e:
        st.error(f"Scaling Error: Data dimensions mismatch. Ensure you have exactly {len(FEATURE_NAMES)} features.")
        st.stop()


    # 5c. Make the prediction
    prediction = model.predict(scaled_input)[0]
    
    # 5d. Map the numerical prediction to the health status labels
    health_status_map = {
        0: {"label": "🟢 HEALTHY - Stable Ecosystem", "color": "green"},
        1: {"label": "🟡 STRESSED - Requires Monitoring", "color": "orange"},
        2: {"label": "🔴 CRITICAL - Immediate Intervention Needed", "color": "red"}
    }
    
    result = health_status_map.get(prediction, {"label": "UNKNOWN STATUS", "color": "gray"})
    
    # --- 6. Display Result ---
    st.subheader("Habitat Health Prediction:")
    
    # Display the result prominently using Markdown and HTML for coloring
    st.markdown(
        f"<h1 style='text-align: center; color: {result['color']};'>{result['label']}</h1>", 
        unsafe_allow_html=True
    )

    if prediction == 2:
        st.error("The current conditions are highly detrimental to the habitat. Immediate action is advised.")
    elif prediction == 1:
        st.warning("Conditions indicate mild stress. Increased monitoring of water or soil is advised.")
    else:
        st.success("The habitat appears resilient under these conditions. Continue monitoring.")