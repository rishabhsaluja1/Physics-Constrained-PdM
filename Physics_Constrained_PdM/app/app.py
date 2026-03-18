import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import numpy as np
import pickle
import pandas as pd
from features.feature_eng import compute_physics_features
from features.physics_features import compute_physics_violation
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# PAGE CONFIG 
st.set_page_config(page_title="Predictive Maintenance", layout="wide")


# HEADER 
st.markdown("""
# 🔧 Physics-Constrained Predictive Maintenance System
### Industrial IoT Failure Prediction using ML + Physics Constraints
""")


# Load Model
MODEL_PATH = os.path.join(BASE_DIR, "models", "physics_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found! Run training first.")
    st.stop()

model = pickle.load(open(MODEL_PATH, "rb"))


# Sidebar Inputs
st.sidebar.header("Sensor Inputs")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

torque = st.sidebar.slider("Torque (Nm)", 0.0, 100.0, 50.0)
rpm = st.sidebar.slider("Rotational Speed (RPM)", 0, 3000, 1500)
tool_wear = st.sidebar.slider("Tool Wear (min)", 0, 300, 100)
air_temp = st.sidebar.slider("Air Temperature (K)", 290, 320, 300)
process_temp = st.sidebar.slider("Process Temperature (K)", 300, 350, 320)


# Sidebar Model Info 
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Model Info")
st.sidebar.write("""
- Model: XGBoost (Physics-Constrained)  
- Features: 11  
- Includes: ML + Physics + XAI  
""")


# Load feature columns
feature_columns = pickle.load(open("models/feature_columns.pkl", "rb"))


# Create input dataframe
input_df = pd.DataFrame({
    "Type": [machine_type],
    "torque": [torque],
    "rpm": [rpm],
    "tool_wear": [tool_wear],
    "air_temp": [air_temp],
    "process_temp": [process_temp]
})

type_mapping = {"L": 0, "M": 1, "H": 2}
input_df["Type"] = input_df["Type"].map(type_mapping)

# Feature Engineering
input_df = compute_physics_features(input_df)
input_df = compute_physics_violation(input_df)

input_df = input_df[feature_columns]

# Scaling
scaler = pickle.load(open("models/scaler.pkl", "rb"))
features = scaler.transform(input_df)

# Prediction
if st.button("Predict Failure"):

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    st.markdown("## 📊 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Failure Probability", f"{probability:.2f}")

    with col2:
        st.progress(float(probability))

    # Styled Result Box 
    if prediction == 1:
        st.markdown(
            f"""
            <div style="padding:20px;border-radius:10px;background-color:#3b0a0a">
            <b style="color:#ff4b4b;">HIGH FAILURE RISK</b><br>
            Probability: {probability:.2f}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="padding:20px;border-radius:10px;background-color:#0a3b1a">
            <b style="color:#00ff88;">MACHINE HEALTHY</b><br>
            Probability: {probability:.2f}
            </div>
            """,
            unsafe_allow_html=True
        )


    # Input Display 
    with st.expander("Input Data"):
        st.dataframe(input_df)

