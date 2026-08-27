"""
dashboard.py
Streamlit app: view Machakos's NDVI/rainfall trend and predicted
yield-risk category on an interactive map.

Run with: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium
import joblib
import os

st.set_page_config(page_title="Kenya Farm Yield & Drought Risk", layout="wide")

st.title("🌾 Machakos Farm Yield & Drought Risk Dashboard")
st.caption("NDVI + rainfall-based risk scoring, built from real satellite data and KNBS yield records")

# --- Load data ---
DATA_PATH = "data/processed/features_with_labels.csv"
MODEL_PATH = "models/yield_risk_model.pkl"

if not os.path.exists(DATA_PATH):
    st.error(f"Could not find {DATA_PATH}. Run the feature engineering notebook first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

st.sidebar.header("Select year")
selected_year = st.sidebar.selectbox("Season year", sorted(df["year"].unique(), reverse=True))

row = df[df["year"] == selected_year].iloc[0]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("NDVI trend (2015–2025)")
    fig = px.line(df, x="year", y="ndvi_mean", markers=True,
                  title="Mean growing-season NDVI over time")
    fig.add_vline(x=selected_year, line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rainfall trend")
    fig2 = px.bar(df, x="year", y="rainfall_mm_mean",
                   title="Mean growing-season rainfall (mm/day avg)")
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.subheader(f"Risk assessment — {selected_year}")
    risk = row["risk_label"]
    color = {"Low Risk": "green", "Medium Risk": "orange", "High Risk": "red"}.get(risk, "gray")
    st.markdown(f"### :{color}[{risk}]")

    label_source = row["label_source"]
    if label_source == "real_yield":
        st.metric("Actual maize yield", f"{row['yield_mt_ha']:.2f} MT/ha")
        st.caption("Based on real KNBS yield data")
    else:
        st.caption("⚠️ No yield record for this year — risk label estimated from NDVI/rainfall anomaly")

    st.metric("NDVI (mean)", f"{row['ndvi_mean']:.2f}")
    st.metric("Rainfall (mean mm/day)", f"{row['rainfall_mm_mean']:.2f}")

st.subheader("Machakos County")
m = folium.Map(location=[-1.52, 37.27], zoom_start=9)
folium.Marker(
    [-1.52, 37.27],
    popup=f"Machakos — {selected_year}: {risk}",
    icon=folium.Icon(color=color)
).add_to(m)
st_folium(m, width=900, height=400)

st.divider()
st.caption(
    "Data sources: MODIS NDVI and CHIRPS rainfall via Google Earth Engine. "
    "Maize yield data from KNBS (2012–2018, 2020). "
    "This is a portfolio demo project — not an operational early-warning tool."
)