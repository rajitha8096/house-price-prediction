import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="HouseVision AI", layout="wide")

# ---------------- LOAD MODEL ----------------
model = joblib.load("house_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("dataset.csv")

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------
st.sidebar.title("🏠 HouseVision AI")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict", "Analytics", "History"]
)

# ===================================================
# ===================================================
# HOME
# ===================================================
# ===================================================
# HOME (CyberShield Style Layout)
# ===================================================
if page == "Home":

    st.markdown("""
        <style>
        .hero-title {
            font-size: 48px;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .hero-sub {
            font-size: 18px;
            color: #9aa4b2;
            margin-bottom: 30px;
        }
        .feature-box {
            text-align: center;
            padding: 20px;
        }
        .feature-title {
            font-size: 20px;
            font-weight: 600;
            margin-top: 10px;
        }
        .feature-desc {
            font-size: 14px;
            color: #9aa4b2;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div class='hero-title'>🏠 HouseVision AI</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='hero-sub'>AI-powered property valuation platform designed to analyze housing features and estimate accurate market prices.</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>📊</div>
                <div class='feature-title'>Smart Price Estimation</div>
                <div class='feature-desc'>
                Uses trained regression models to predict house prices accurately.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>🤖</div>
                <div class='feature-title'>Machine Learning Model</div>
                <div class='feature-desc'>
                Built using cleaned housing data with scaling and transformation.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class='feature-box'>
                <div style='font-size:40px;'>📈</div>
                <div class='feature-title'>Interactive Analytics</div>
                <div class='feature-desc'>
                Visualize price distribution and property trends dynamically.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info("👉 Navigate to 'Predict' to estimate house prices instantly.")
