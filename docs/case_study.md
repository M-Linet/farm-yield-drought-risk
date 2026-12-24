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

> **Corrected in December 2026.** The first version treated 72.7% accuracy as a sign of real skill
> and reported the two recall figures the wrong way round.

- **All 11 seasons:** 8 correct (72.7%)
- **6 seasons with proxy labels:** 6 correct
- **5 seasons with recorded yields:** 2 correct

The proxy labels were calculated from the NDVI and rainfall anomalies that the model also receives
as inputs. This is target leakage: the model can score well on those seasons by recovering the
labelling rule. The five recorded yields are the only fair test, and the model does poorly on them.

Over all 11 seasons, High Risk recall is 0.83 and Not High Risk recall is 0.60.

Within the five recorded seasons, higher NDVI went with lower yield (correlation -0.62), and rainfall
had a weak negative correlation (-0.20). Five points cannot establish a relationship either way.

## Limitations

- **Only 5 of 11 years have real ground-truth yield labels**; the rest rely on an anomaly-based
  proxy calculated from the model's own inputs, which makes accuracy on those years meaningless.
- **11 data points total**, with 5 real outcomes, is too few to train or judge a classifier.
- **250m MODIS resolution** averages across many smallholder plots — it can miss localized
  crop stress that finer-resolution Sentinel-2 imagery might catch.
- **2019 is missing entirely** from the public yield dataset used here.
- The **March–August season window is a general approximation**, not verified against
  Machakos-specific agronomic calendars.

## Next steps

The model should not inform farmers, bulletins or planning. A sound version needs recorded yields for
many counties and years, yield itself as the target, testing on unseen years, and a simple baseline
to beat.

## Links

- Code: https://github.com/M-Linet/farm-yield-drought-risk
