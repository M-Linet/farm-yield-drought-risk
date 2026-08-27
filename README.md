# 🌾 Machakos Farm Yield & Drought Risk Model

**Predicting maize yield risk in a drought-prone Kenyan county using satellite vegetation
data, rainfall records, and machine learning — deployed as a live, interactive dashboard.**

🔗 **[Live Dashboard](#)** *(add your Streamlit Community Cloud link here)*
📄 **[Full Case Study](docs/case_study.md)**

---

## The problem

Machakos County is semi-arid and highly rainfall-dependent — maize yields here have swung
from as low as **0.31 MT/ha to as high as 0.97 MT/ha** across recent years. Farmers, county
agriculture officers, and NGOs typically find out a season has failed only after harvest.

This project asks a simple question: **can satellite data that's available in near real-time
flag drought/yield risk early enough to matter?**

## What it does

1. Pulls **NDVI** (vegetation health, via MODIS satellite imagery) and **rainfall** (via CHIRPS)
   for Machakos, 2015–2025, using Google Earth Engine
2. Combines this with **real historical maize yield data from KNBS** (2012–2018, 2020) to train
   a risk classifier
3. Predicts a **High Risk / Not High Risk** label for each growing season
4. Serves it all through a live, interactive dashboard — pick a year, see the trend, see the
   prediction

![dashboard preview](docs/dashboard_screenshot.png)
*(add a screenshot or GIF of your deployed dashboard here — this is the first thing recruiters look at)*

## Results

| Metric | Value |
|---|---|
| Leave-one-out accuracy | **72.7%** |
| High Risk recall | 0.60 |
| Not High Risk recall | 0.83 |

With only 11 years of usable data, this isn't a production-grade model — it's a proof that
the underlying signal is real: NDVI and rainfall anomalies track meaningfully with actual
recorded yield outcomes. Full breakdown, limitations, and next steps are in the
**[case study](docs/case_study.md)**.

## Tech stack

| Layer | Tools |
|---|---|
| Data | Google Earth Engine (MODIS NDVI, CHIRPS rainfall), KNBS yield statistics |
| Geospatial | `geopandas`, `folium` |
| Modeling | `scikit-learn` (logistic regression, leave-one-out CV) |
| Dashboard | `streamlit`, `plotly` |
| Deployment | Streamlit Community Cloud |

## Repo structure

```
farm-yield-drought-risk/
├── data/
│   ├── raw/                          # NDVI, rainfall, and yield source data
│   └── processed/features_with_labels.csv   # final modeling dataset
├── notebooks/
│   ├── 01_data_collection.ipynb      # pull NDVI + rainfall from Earth Engine
│   ├── 02_feature_engineering.ipynb  # season-level aggregation + anomalies
│   └── 03_labels_and_merge.ipynb     # merge yield data, train, evaluate
├── src/
│   ├── gee_utils.py                  # Earth Engine data-pulling functions
│   ├── features.py                   # feature engineering + labeling
│   └── model.py                      # training + evaluation
├── app/dashboard.py                  # live Streamlit app
├── models/yield_risk_model.pkl       # trained classifier
└── docs/case_study.md                # full write-up: problem, data, results, limitations
```

## Run it yourself

```bash
git clone https://github.com/M-Linet/farm-yield-drought-risk.git
cd farm-yield-drought-risk

python -m venv venv
source venv/bin/activate   # venv\Scripts\activate on Windows
pip install -r requirements.txt

earthengine authenticate   # one-time, free account at earthengine.google.com

streamlit run app/dashboard.py
```

## Data sources

- **NDVI**: [Google Earth Engine](https://earthengine.google.com/) — MODIS MOD13Q1 (250m, 16-day composites)
- **Rainfall**: CHIRPS via Earth Engine
- **Maize yield**: [Kenya National Bureau of Statistics](https://www.knbs.or.ke/) county production data
- **County boundaries**: [GADM](https://gadm.org/)

## What's next

- Extend to additional counties for a broader, more generalizable model
- Incorporate soil moisture data alongside NDVI and rainfall
- Move to higher-resolution Sentinel-2 imagery for finer spatial detail
- Explore an SMS-based farmer alert system as a real deployment path

---
*Built as part of a data science portfolio focused on ML, geospatial analysis, and
socially-relevant applications for Kenya.*
