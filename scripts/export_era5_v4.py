"""Download daily ERA5-Land values for every v4 grid cell to data/v4/era5_v4_<year>.csv.

The v4 grid sits on ERA5-Land pixel centres (multiples of 0.1°), so each cell maps to
one pixel. Lags and rolling windows are computed locally in build_features_v4.py.
Starts 2020-12-01 so 30-day antecedent windows exist for the first 2021 samples.

Run from repo root:  python scripts/export_era5_v4.py
Fetched month by month through getDownloadURL, so no Drive round-trip is needed.
"""
import io
import sys
from pathlib import Path

import ee
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import OUT, build_grid  # noqa: E402

PROJECT = "fire-risk-analysis-497821"
BANDS = ["temperature_2m", "temperature_2m_max", "dewpoint_temperature_2m",
         "u_component_of_wind_10m", "v_component_of_wind_10m",
         "total_precipitation_sum", "volumetric_soil_water_layer_1"]
PERIODS = {2021: ("2020-12-01", "2022-01-01"),
           2022: ("2022-01-01", "2023-01-01"),
           2023: ("2023-01-01", "2024-01-01")}


def download_table(fc, selectors):
    url = fc.getDownloadURL(filetype="csv", selectors=selectors)
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))

if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    grid = build_grid()
    cells = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"cell_id": int(c)})
        for c, lat, lon in grid[["cell_id", "lat", "lon"]].itertuples(index=False)])
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(BANDS)
    scale = era5.first().projection().nominalScale()

    def per_day(img):
        date = img.date().format("YYYY-MM-dd")
        return img.reduceRegions(cells, ee.Reducer.first(), scale) \
                  .map(lambda f: f.set("date", date).setGeometry(None))

    for year, (start, end) in PERIODS.items():
        months = pd.date_range(start, end, freq="MS")
        parts = [download_table(era5.filterDate(str(a.date()), str(b.date())).map(per_day).flatten(),
                                ["cell_id", "date"] + BANDS)
                 for a, b in zip(months[:-1], months[1:])]
        df = pd.concat(parts)
        assert df.groupby("date").size().eq(len(grid)).all(), "missing cells on some days"
        df.to_csv(OUT / f"era5_v4_{year}.csv", index=False)
        print(f"era5_v4_{year}: {len(df)} rows, {df.date.nunique()} days")
