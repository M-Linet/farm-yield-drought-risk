# Machakos Farm Yield & Drought Risk Model

**An exploratory look at satellite vegetation, rainfall and maize yields in a drought-prone
Kenyan county, and at why this dataset is too small to predict yield risk.**

> **Correction, December 2026.** An earlier version reported 72.7% accuracy as evidence that the
> satellite signal predicts yield. It does not show that. See [Results](#results). The dashboard also
> showed the two risk categories the wrong way round, which is now fixed.

 **[Live Dashboard](https://farm-yield-drought-risk-js3rp2hbuwo5cgvnqdxfux.streamlit.app/)** 
 **[Full Case Study](docs/case_study.md)**

---

## The problem

Machakos County is semi-arid and highly rainfall-dependent, maize yields here have swung
from as low as **0.31 MT/ha to as high as 0.97 MT/ha** across recent years. Farmers, county
agriculture officers, and NGOs typically find out a season has failed only after harvest.

This project asks a simple question: **can satellite data that's available in near real-time
flag drought/yield risk early enough to matter?**

## What it does

1. Pulls **NDVI** (vegetation health, via MODIS satellite imagery) and **rainfall** (via CHIRPS)
   for Machakos, 2015–2025, using Google Earth Engine
2. Adds maize yields from KNBS. Only 5 of the 11 seasons (2015 to 2018, and 2020) have one
3. Labels those 5 seasons from recorded yield, and the other 6 from the satellite data itself
4. Fits a small logistic regression and shows the seasons in an interactive dashboard

## Results

**The model has no demonstrated ability to predict yield risk.**

| Leave-one-out test | Correct |
|---|---|
| All 11 seasons | 8 (72.7%) |
| 6 seasons labelled from the satellite data | 6 |
| **5 seasons labelled from recorded yields** | **2** |

- **Target leakage.** Six labels were calculated from the same NDVI and rainfall values the model
  uses as inputs, so getting them right shows only that it recovered the labelling rule.
- **Swapped recall.** The first version listed the class names in the wrong order. High Risk recall
  over all 11 seasons is 0.83 and Not High Risk recall is 0.60, not the reverse.
- **The real seasons do not show the expected pattern.** Across the five recorded yields, greener
  seasons had lower yields (correlation -0.62). Five points are too few to conclude anything.

Run `python src/evaluate.py` to reproduce these figures. More detail is in the
**[case study](docs/case_study.md)**.

## Tech stack

| Layer | Tools |
|---|---|
| Data | Google Earth Engine (MODIS NDVI, CHIRPS rainfall), KNBS yield statistics |
| Geospatial | `geopandas`, `folium` |
| Modeling | `scikit-learn` (logistic regression) |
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
│   ├── model.py                      # training functions
│   └── evaluate.py                   # reproduces the results above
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

## What a sound version needs

- Recorded yields for many counties and years, so that every label is real
- Yield in tonnes per hectare as the target, instead of risk categories
- Testing on years and counties the model has not seen
- A comparison with a simple baseline, such as each county's average yield
