"""Download per-cell static, yearly and monthly features for the v4 grid into data/v4/.

Everything is aggregated over the 0.1° cell square. Time-varying layers are exported per
calendar month / year; build_features_v4.py joins the PREVIOUS month / year to each sample,
so no layer can contain post-fire information (audit issues C5, M2, M3).

Run from repo root:  python scripts/export_cell_features_v4.py
Writes cells_static_v4.csv, cells_yearly_v4.csv, cells_monthly_v4.csv.
"""
import sys
from pathlib import Path

import ee
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import OUT, RES, build_grid  # noqa: E402
from export_era5_v4 import download_table  # noqa: E402

PROJECT = "fire-risk-analysis-497821"
MONTHS = ("2020-12-01", "2024-01-01")
YEARS = [2020, 2021, 2022]          # used as "previous year" for 2021-2023 samples
WORLDCOVER = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50}


def export(fc, name, selectors):
    df = download_table(fc, selectors)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{name}: {len(df)} rows")


def cell_squares(grid):
    h = RES / 2
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle([lon - h, lat - h, lon + h, lat + h]), {"cell_id": int(c)})
        for c, lat, lon in grid[["cell_id", "lat", "lon"]].itertuples(index=False)])


def static_image():
    dem = ee.Image("USGS/SRTMGL1_003")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    pop = ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP").filter(
        ee.Filter.eq("system:index", "2020")).first()
    bands = [dem.rename("elevation"), ee.Terrain.slope(dem).rename("slope"),
             pop.divide(0.01).rename("pop_density")]  # people per 100 m pixel -> per km²
    bands += [wc.eq(v).rename(f"frac_{k}") for k, v in WORLDCOVER.items()]
    return ee.Image.cat(bands)


def yearly_image(year):
    lc = ee.ImageCollection("MODIS/061/MCD12Q1").filter(
        ee.Filter.calendarRange(year, year, "year")).first().select("LC_Type1")
    ntl = ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V21").select("average").merge(  # V21: ≤2021
        ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V22").select("average")).filter(
        ee.Filter.calendarRange(year, year, "year")).first().select("average")
    return ee.Image.cat([lc.eq(12).Or(lc.eq(14)).rename("frac_cropland_modis"),
                         ntl.rename("nightlights")]).set("year", year)


def monthly_image(start):
    start = ee.Date(start)
    end = start.advance(1, "month")
    ndvi = ee.ImageCollection("MODIS/061/MOD13A3").filterDate(start, end) \
        .select("NDVI").mean().multiply(0.0001).rename("ndvi")
    sr = ee.ImageCollection("MODIS/061/MOD09A1").filterDate(start, end).mean()
    ndmi = sr.normalizedDifference(["sur_refl_b02", "sur_refl_b06"]).rename("ndmi")
    lst = ee.ImageCollection("MODIS/061/MOD11A2").filterDate(start, end) \
        .select("LST_Day_1km").mean().multiply(0.02).subtract(273.15).rename("lst_day")
    s1 = ee.ImageCollection("COPERNICUS/S1_GRD").filterDate(start, end) \
        .filter(ee.Filter.eq("instrumentMode", "IW")) \
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")) \
        .select(["VV", "VH"]).mean().rename(["sar_vv", "sar_vh"])
    return ee.Image.cat([ndvi, ndmi, lst, s1]).set("month", start.format("YYYY-MM"))


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    grid = build_grid()
    cells = cell_squares(grid)

    st = static_image()
    export(st.reduceRegions(cells, ee.Reducer.mean(), 100).map(lambda f: f.setGeometry(None)),
           "cells_static_v4", ["cell_id"] + st.bandNames().getInfo())

    def per_year(y):
        img = yearly_image(y)
        return img.reduceRegions(cells, ee.Reducer.mean(), 500) \
                  .map(lambda f: f.set("year", y).setGeometry(None))
    export(ee.FeatureCollection([per_year(y) for y in YEARS]).flatten(),
           "cells_yearly_v4", ["cell_id", "year", "frac_cropland_modis", "nightlights"])

    parts = []
    for m in pd.date_range(*MONTHS, freq="MS")[:-1]:
        d = str(m.date())
        fc = monthly_image(d).reduceRegions(cells, ee.Reducer.mean(), 250) \
            .map(lambda f: f.set("month", d[:7]).setGeometry(None))
        parts.append(download_table(fc, ["cell_id", "month", "ndvi", "ndmi", "lst_day", "sar_vv", "sar_vh"]))
    pd.concat(parts).to_csv(OUT / "cells_monthly_v4.csv", index=False)
    print(f"cells_monthly_v4: {sum(map(len, parts))} rows")
