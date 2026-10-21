"""Full-grid FWI baseline: CEMS fire danger reanalysis (Vitolo et al. 2020) for NE India, 2021-2023.
Replaces the 40-cell hand-rolled FWI experiment (audit issue C6).

Setup (once):
  1. Register at https://ewds.climate.copernicus.eu and accept the dataset licence on
     https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1
  2. ~/.cdsapirc:
        url: https://ewds.climate.copernicus.eu/api
        key: <your EWDS API key>
  3. pip install cdsapi xarray cfgrib eccodes

Run from repo root:  python scripts/download_cems_fwi_v4.py   -> data/v4/cems_fwi_v4.csv
Each 0.1° cell takes the value of the nearest CEMS grid point (GRIB may come as a point list).
"""
import sys
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import OUT  # noqa: E402

YEARS = ["2020", "2021", "2022", "2023"]  # 2020 only for December spin-over; harmless otherwise
AREA = [29.75, 87.75, 21.75, 97.5]        # N, W, S, E
VARIABLES = {  # EWDS request name -> (netCDF short name, output column)
    "fire_weather_index": ("fwinx", "fwi"),
    "fine_fuel_moisture_code": ("ffmcode", "ffmc"),
    "duff_moisture_code": ("dufmcode", "dmc"),
    "drought_code": ("drtcode", "dc"),
    "initial_fire_spread_index": ("infsinx", "isi"),
    "build_up_index": ("fbupinx", "bui"),
}

def to_cells(ds, grid):
    """Nearest CEMS point for every v4 cell -> long table cell_id, date, fwi, ffmc, ..."""
    pts = ds.stack(values=("latitude", "longitude")) if "values" not in ds.dims else ds
    lat = pts.latitude.values
    lon = np.where(pts.longitude.values > 180, pts.longitude.values - 360, pts.longitude.values)
    _, idx = cKDTree(np.c_[lat, lon]).query(np.c_[grid.lat, grid.lon])
    cells = pts.isel(values=xr.DataArray(idx, dims="cell"))
    df = cells.drop_vars([c for c in ("latitude", "longitude", "values") if c in cells.coords]) \
        .to_dataframe().reset_index()
    df["cell_id"] = grid.cell_id.to_numpy()[df.cell.to_numpy()]
    t = "valid_time" if "valid_time" in df else "time"
    df["date"] = pd.to_datetime(df[t]).dt.normalize()
    df = df.rename(columns={s: c for s, c in VARIABLES.values()})
    return df[["cell_id", "date"] + [c for _, c in VARIABLES.values()]]


if __name__ == "__main__":
    client = cdsapi.Client()
    files = []
    for y in YEARS:
        f = OUT / f"cems_fwi_{y}.grib"  # EWDS offers only GRIB for this dataset
        if not f.exists() or f.stat().st_size == 0:  # retry interrupted downloads
            client.retrieve("cems-fire-historical-v1", {
                "product_type": "reanalysis", "variable": list(VARIABLES),
                "dataset_type": "consolidated_dataset", "system_version": ["4_1"],
                "year": [y], "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "grid": "0.25/0.25", "area": AREA, "data_format": "grib",
            }).download(str(f))
        files.append(f)

    ds = xr.concat([xr.open_dataset(f, engine="cfgrib") for f in files], dim="time")
    names = [s for s, _ in VARIABLES.values()]
    missing = [n for n in names if n not in ds]
    assert not missing, f"unexpected GRIB variable names, missing {missing}; have {list(ds.data_vars)}"
    out = to_cells(ds[names], pd.read_csv(OUT / "grid_cells.csv"))
    assert out.fwi.notna().mean() > 0.95, "FWI mostly missing; check AREA / grid alignment"
    out.to_csv(OUT / "cems_fwi_v4.csv", index=False)
    print(f"cems_fwi_v4: {len(out)} rows, {out.date.nunique()} days, {out.fwi.isna().mean():.2%} NaN")
