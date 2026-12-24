"""
dashboard.py
Streamlit app: view Machakos's NDVI/rainfall trend and the category a small
demonstration model gives each season.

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
st.caption("Satellite vegetation and rainfall for 11 seasons, with recorded maize yields for 5 of them")
st.warning(
    "Correction, December 2026: earlier versions of this page showed the two risk categories the wrong way round. "
    "The model also has no demonstrated skill. Six of its 11 training labels were calculated from the same "
    "satellite data it uses as input, and it gets only 2 of the 5 seasons with recorded yields right. "
    "Do not use it to judge drought or yield risk."
)

# --- Load data and model ---
DATA_PATH = "data/processed/features_with_labels.csv"
MODEL_PATH = "models/yield_risk_model.pkl"

if not os.path.exists(DATA_PATH):
    st.error(f"Could not find {DATA_PATH}. Run the feature engineering notebook first.")
    st.stop()

if not os.path.exists(MODEL_PATH):
    st.error(f"Could not find {MODEL_PATH}. Run the model training + save step in your notebook first.")
    st.stop()

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

FEATURE_COLS = ["ndvi_mean", "rainfall_mm_mean", "ndvi_mean_anomaly", "rainfall_mm_mean_anomaly"]

# The model was trained with LabelEncoder, which sorts names: 0 = High Risk, 1 = Not High Risk
X_all = df[FEATURE_COLS]
df["predicted_risk_binary"] = model.predict(X_all)
df["predicted_risk_label"] = df["predicted_risk_binary"].map({0: "High Risk", 1: "Not High Risk"})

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
    st.subheader(f"Model output for {selected_year}")
    predicted = row["predicted_risk_label"]
    pred_color = {"Not High Risk": "green", "High Risk": "red"}.get(predicted, "gray")
    st.markdown(f"### :{pred_color}[{predicted}]")
    st.caption("For demonstration only. The model was trained on this season, so this is not a forecast.")

    st.divider()

    st.subheader("Historical record (for comparison)")
    historical = row["risk_label"]
    label_source = row["label_source"]
    if label_source == "real_yield":
        st.metric("Actual maize yield", f"{row['yield_mt_ha']:.2f} MT/ha")
        st.write(f"Historical label: **{historical}** (from real KNBS yield data)")
    else:
        st.write(f"Historical label: **{historical}** (estimated from anomaly, no yield record)")

    match = "Matches" if (predicted == "High Risk") == (historical == "High Risk") else "Differs from"
    st.caption(f"{match} the historical/proxy label for this year")

    st.divider()
    st.metric("NDVI (mean)", f"{row['ndvi_mean']:.2f}")
    st.metric("Rainfall (mean mm/day)", f"{row['rainfall_mm_mean']:.2f}")

st.subheader("Machakos County")
m = folium.Map(location=[-1.52, 37.27], zoom_start=9)
folium.Marker(
    [-1.52, 37.27],
    popup=f"Machakos — {selected_year}: {predicted}",
    icon=folium.Icon(color=pred_color)
).add_to(m)
st_folium(m, width=900, height=400)

st.divider()
st.caption(
    "Data sources: MODIS NDVI and CHIRPS rainfall via Google Earth Engine. "
    "Maize yield data from KNBS (2012–2018, 2020). Model: logistic regression, "
    "trained on 11 seasons, only 5 with recorded yields. In leave-one-out testing it got 2 of those 5 right. "
    "This is a portfolio demo project, not an early warning tool."
)