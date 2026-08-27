# Smallholder Farm Yield & Drought Risk Model — Kenya 🌾🛰️

Predicting crop yield risk at the ward/county level using satellite vegetation data (NDVI),
rainfall records, and soil features — built as an end-to-end, deployable data science project.

> **Why this project matters**: Kenya's agriculture sector employs ~40% of the population and is
> highly climate-sensitive. A tool that flags drought/yield risk early can support farmers, NGOs,
> and county governments in resource allocation and early warning — a real social-impact use case,
> not just a Kaggle exercise.

---

## 🎯 Project Goal

Build a model + dashboard that:
1. Ingests satellite (NDVI) and rainfall data for a chosen Kenyan county/ward
2. Predicts a **yield-risk score or class** (e.g. Low / Medium / High risk) per season
3. Visualizes results on an interactive map + dashboard, deployed and shareable via a link

---

## 🗺️ Roadmap (suggested order)

| Phase | What you do | Output |
|---|---|---|
| 1. Scoping | Pick ONE county (e.g. Machakos, Kitui, Makueni — drought-prone, good data availability) and ONE crop (maize is easiest to find yield data for) | `docs/scope.md` |
| 2. Data collection | Pull NDVI/rainfall via Google Earth Engine; get ward boundaries (GADM); find historical yield data (FAO, KNBS, Kenya Ag & Livestock stats) | Raw data in `data/raw/` |
| 3. Feature engineering | Aggregate NDVI/rainfall per ward per season; compute anomalies vs. long-term average | `data/processed/features.csv` |
| 4. Modeling | Baseline (logistic regression) → XGBoost/Random Forest classifier or regressor | `models/` + evaluation notebook |
| 5. Dashboard | Streamlit app: pick a ward, see risk score + map + historical trend | `app/dashboard.py` |
| 6. Deployment | Deploy free on Streamlit Community Cloud or Render | Live link |
| 7. Write-up | Case study: problem → data → approach → result → impact (for your portfolio site/GitHub README) | `docs/case_study.md` |

**Suggested timeline:** 3–4 weekends if working part-time. Don't aim for perfect accuracy —
aim for a clean, deployed, well-explained pipeline. That's what gets noticed.

---

## 📦 Tech Stack

- **Data**: Google Earth Engine Python API (`earthengine-api`), NASA POWER / CHIRPS rainfall
- **Geo**: `geopandas`, `shapely`, ward/county boundaries from GADM or Kenya OpenData
- **Modeling**: `scikit-learn`, `xgboost`
- **Dashboard**: `streamlit`, `plotly`, `folium`
- **Deployment**: Streamlit Community Cloud (free tier) or Render

---

## 📁 Repo Structure

```
farm-yield-drought-risk/
├── data/
│   ├── raw/            # untouched downloads (NDVI, rainfall, boundaries)
│   └── processed/       # cleaned feature tables
├── notebooks/
│   └── 01_data_collection.ipynb
├── src/
│   ├── gee_utils.py     # Earth Engine data pulling helpers
│   ├── features.py      # feature engineering functions
│   └── model.py         # training + evaluation
├── app/
│   └── dashboard.py     # Streamlit app
├── models/              # saved trained models (.pkl)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Authenticate Earth Engine (one-time, free account at earthengine.google.com)
earthengine authenticate
```

Then open `notebooks/01_data_collection.ipynb` to start pulling data.

---

## 📊 Data Sources (all free)

- **NDVI / Satellite imagery**: [Google Earth Engine](https://earthengine.google.com/) — Sentinel-2 (10m, 2015+) or MODIS (250m, 2000+, longer history)
- **Rainfall**: CHIRPS (via Earth Engine) or [NASA POWER](https://power.larc.nasa.gov/)
- **Administrative boundaries**: [GADM](https://gadm.org/) (county/ward shapefiles for Kenya)
- **Historical yield/production data**: [Kenya National Bureau of Statistics](https://www.knbs.or.ke/), [FAOSTAT](https://www.fao.org/faostat/)
- **Drought monitoring reference**: [Kenya Meteorological Department](https://meteo.go.ke/), NDMA drought bulletins

---

## 💡 Portfolio Framing Tips

- Lead your README/case study with the **problem and impact**, not the code.
- Include a screenshot or GIF of the deployed dashboard at the top.
- Be honest about model limitations (data sparsity, ground-truth yield data gaps) — this shows
  maturity, not weakness.
- Mention this could plug into NDMA or county early-warning systems — ties it to a real institution.
