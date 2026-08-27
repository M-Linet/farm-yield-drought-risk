# Case Study: Smallholder Farm Yield & Drought Risk Model — Machakos County, Kenya

## Problem

Machakos County is a semi-arid, drought-prone region where maize is a dominant crop, and
yields swing sharply year to year with rainfall variability (real yields in this dataset
ranged from **0.31 to 0.97 MT/ha** across 2012–2020). Farmers, county agriculture officers,
and NGOs currently rely on yield outcomes being reported *after* a season fails. This project
asks: **can satellite vegetation and rainfall data, available in near real-time, flag
elevated drought/yield risk before or during the growing season** — early enough to inform
input support, relief planning, or farmer advisories?

## Data

- **NDVI (vegetation health)**: MODIS MOD13Q1, 250m resolution, 16-day composites, pulled via
  Google Earth Engine for 2015–2025.
- **Rainfall**: CHIRPS daily precipitation estimates, also via Earth Engine, same date range.
- **Maize yield (ground truth)**: Kenya National Bureau of Statistics (KNBS) county-level
  production data, covering **2012–2018 and 2020** (2019 is missing from the public source —
  a genuine data gap, not an error in this pipeline).
- **Region**: Machakos County, chosen for its drought exposure and reasonable data availability
  relative to other semi-arid counties.

Growing season was defined as **March–August**, approximating Machakos's long-rains maize
season.

## Approach

1. Aggregated NDVI and rainfall into season-level summaries per year (mean, min, max, std).
2. Computed each year's anomaly relative to the 2015–2025 average — capturing "worse/better
   than usual" rather than absolute values.
3. Where real yield data existed (5 of 11 years: 2015, 2016, 2017, 2018, 2020), converted yield
   into a risk label using fixed thresholds. Where it didn't (2019, 2021–2025), derived a proxy
   label from the combined NDVI + rainfall anomaly instead.
4. **Collapsed to a binary target** (High Risk vs. Not High Risk) rather than the original
   three-class scheme — with only 11 total rows and just one Medium Risk example, three-class
   classification would not have been statistically meaningful.
5. Trained a logistic regression classifier and evaluated it with **leave-one-out
   cross-validation**, the appropriate choice for a dataset this small — a standard train/test
   split would leave only 2–3 test rows and produce an unstable, uninformative metric.

## Results

- **Leave-one-out accuracy: 72.7%** (8 of 11 years correctly classified)
- **Not High Risk**: precision 0.71, recall 0.83
- **High Risk**: precision 0.75, recall 0.60

The recall gap is the most important number here: the model **misses 2 of 5 actual
high-risk years**. In a real early-warning context, a missed drought year is the costlier
error — this is a genuine limitation of the current model, not a footnote.

NDVI and rainfall moved together with yield in intuitively sensible ways: 2015 (the best
recorded yield, 0.97 MT/ha) also had strong rainfall in the satellite record, and years with
low rainfall anomalies consistently tracked toward the High Risk proxy label.

## Limitations

- **Only 5 of 11 years have real ground-truth yield labels**; the rest rely on an anomaly-based
  proxy, which is a reasonable stand-in but not verified against actual harvest outcomes.
- **11 data points total** is a small sample for any classifier — leave-one-out accuracy should
  be read as a directional signal of feature usefulness, not a production-grade performance
  guarantee.
- **250m MODIS resolution** averages across many smallholder plots — it can miss localized
  crop stress that finer-resolution Sentinel-2 imagery might catch.
- **2019 is missing entirely** from the public yield dataset used here.
- The **March–August season window is a general approximation**, not verified against
  Machakos-specific agronomic calendars.

## Impact / Next Steps

- With more historical yield years (or ward-level rather than county-level yield data), the
  same pipeline could support **NDMA drought early-warning bulletins** or **county-level
  agricultural planning**.
- Natural extensions: add more counties for a broader model, incorporate soil moisture data,
  or move to Sentinel-2 NDVI for finer spatial resolution.
- A simple **SMS alert system** for farmers in flagged high-risk seasons would be a compelling
  next layer, turning this from a dashboard into an actionable tool.

## Links

- Live dashboard: [add your Streamlit Community Cloud link here]
- Code: https://github.com/M-Linet/farm-yield-drought-risk
