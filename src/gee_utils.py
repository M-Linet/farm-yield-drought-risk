"""
gee_utils.py
Helper functions for pulling NDVI and rainfall data from Google Earth Engine
for a given region of interest (ROI) and date range.

Before using: run `earthengine authenticate` once in your terminal, and
create a free Earth Engine account at https://earthengine.google.com/
"""

import ee
import pandas as pd


def init_ee(project: str = None):
    """Initialize the Earth Engine session. Pass your GEE project ID if you have one."""
    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project) if project else ee.Initialize()


def get_ndvi_timeseries(roi: ee.Geometry, start_date: str, end_date: str,
                         scale: int = 250) -> pd.DataFrame:
    """
    Pull a monthly NDVI time series for a region using MODIS (MOD13Q1, 250m, 16-day composite).
    Swap to 'COPERNICUS/S2_SR_HARMONIZED' for higher-res Sentinel-2 if you need finer detail
    (more compute-intensive, shorter history).

    Returns a DataFrame with columns: date, ndvi
    """
    collection = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(start_date, end_date)
        .filterBounds(roi)
        .select("NDVI")
    )

    def reduce_image(img):
        mean_dict = img.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=roi, scale=scale, maxPixels=1e9
        )
        return ee.Feature(None, {
            "date": img.date().format("YYYY-MM-dd"),
            "ndvi": mean_dict.get("NDVI"),
        })

    features = collection.map(reduce_image).getInfo()["features"]
    rows = [f["properties"] for f in features]
    df = pd.DataFrame(rows)
    # MODIS NDVI is scaled by 10000
    df["ndvi"] = df["ndvi"].astype(float) / 10000.0
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def get_rainfall_timeseries(roi: ee.Geometry, start_date: str, end_date: str,
                             scale: int = 5000) -> pd.DataFrame:
    """
    Pull daily rainfall estimates from CHIRPS (Climate Hazards Group InfraRed
    Precipitation with Station data) for a region.

    Returns a DataFrame with columns: date, rainfall_mm
    """
    collection = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterDate(start_date, end_date)
        .filterBounds(roi)
    )

    def reduce_image(img):
        mean_dict = img.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=roi, scale=scale, maxPixels=1e9
        )
        return ee.Feature(None, {
            "date": img.date().format("YYYY-MM-dd"),
            "rainfall_mm": mean_dict.get("precipitation"),
        })

    features = collection.map(reduce_image).getInfo()["features"]
    rows = [f["properties"] for f in features]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_ward_boundaries(shapefile_path: str):
    """
    Load ward/county boundaries from a local shapefile (e.g. downloaded from GADM
    or Kenya OpenData) using geopandas, for use as Earth Engine geometries.
    """
    import geopandas as gpd
    gdf = gpd.read_file(shapefile_path)
    return gdf
