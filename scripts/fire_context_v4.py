"""Neighbourhood fire context per grid cell and day, from detections strictly before day t:

- xborder_{25,50}km_7d: detections OUTSIDE India (Bangladesh, Myanmar, Bhutan, China) within
  25 / 50 km of the cell centre over days t-7..t-1 -> do transboundary fires precede Indian onsets?
- upwind_{1,3}d: detections within 30 km on days t-1 (t-3..t-1), each weighted by how directly the
  cell's own ERA5-Land wind on that day blew from the fire towards the cell (max(0, cos angle)) and
  by 1/distance -> does fire spread down-wind?

Run from repo root after fetch_firms_v4.py, build_labels_v4.py and export_era5_v4.py:
    python scripts/fire_context_v4.py   -> data/v4/fire_context_v4.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import CONFIDENCE, END, FIRMS, HISTORY_START, OUT  # noqa: E402

UTM = "EPSG:32646"
UPWIND_KM = 30
# ponytail: FIRMS was fetched for 87.9-97.5°E, 21.8-29.6°N, so the 50 km ring is truncated for the
# few cells within 50 km of that box (far east Arunachal); widen the fetch box if that matters.


def to_km(lon, lat):
    p = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(UTM)
    return np.c_[p.x, p.y] / 1000


def window(daily, n):
    """daily[c, d] -> sum over days d-n..d-1 (never includes d)."""
    cs = np.pad(daily.cumsum(axis=1), ((0, 0), (1, 0)))
    d = np.arange(daily.shape[1])
    return cs[:, d] - cs[:, np.maximum(d - n, 0)]


if __name__ == "__main__":
    grid = pd.read_csv(OUT / "grid_cells.csv")
    cells = to_km(grid.lon, grid.lat)
    days = pd.date_range(HISTORY_START, END)

    f = pd.read_csv(FIRMS, parse_dates=["acq_date"])
    f = f[f.confidence.isin(CONFIDENCE) & (f.type == 0) & f.acq_date.between(HISTORY_START, END)]
    india = gpd.read_file(OUT / "india_adm1.geojson").union_all()
    shapely.prepare(india)
    f["foreign"] = ~shapely.contains_xy(india, f.longitude.to_numpy(), f.latitude.to_numpy())
    xy = to_km(f.longitude, f.latitude)
    f["x"], f["y"] = xy[:, 0], xy[:, 1]
    f["d"] = (f.acq_date - HISTORY_START).dt.days
    print(f"{len(f)} detections, {f.foreign.mean():.1%} outside India")

    era5 = pd.concat(pd.read_csv(p, usecols=["cell_id", "date", "u_component_of_wind_10m",
                                             "v_component_of_wind_10m"], parse_dates=["date"])
                     for p in sorted(OUT.glob("era5_v4_*.csv")))
    era5["d"] = (era5.date - HISTORY_START).dt.days
    u = np.full((len(grid), len(days)), np.nan)
    v = np.full_like(u, np.nan)
    era5 = era5[era5.d >= 0]
    u[era5.cell_id, era5.d] = era5.u_component_of_wind_10m
    v[era5.cell_id, era5.d] = era5.v_component_of_wind_10m

    xb25 = np.zeros((len(grid), len(days)), dtype=np.int32)
    xb50 = np.zeros_like(xb25)
    upw = np.zeros((len(grid), len(days)))
    for d, g in f.groupby("d"):
        tree = cKDTree(g[["x", "y"]].to_numpy())
        fg = g[g.foreign]
        if len(fg):
            ft = cKDTree(fg[["x", "y"]].to_numpy())
            xb25[:, d] = [len(i) for i in ft.query_ball_point(cells, 25)]
            xb50[:, d] = [len(i) for i in ft.query_ball_point(cells, 50)]
        fxy = g[["x", "y"]].to_numpy()
        for c, idx in enumerate(tree.query_ball_point(cells, UPWIND_KM)):
            if not idx or np.isnan(u[c, d]):
                continue
            vec = cells[c] - fxy[idx]                      # fire -> cell
            dist = np.maximum(np.hypot(vec[:, 0], vec[:, 1]), 1.0)
            wind = np.array([u[c, d], v[c, d]])            # direction the air moves to
            speed = np.hypot(*wind)
            if speed < 0.1:
                continue
            cos = (vec @ wind) / (dist * speed)
            upw[c, d] = np.sum(np.maximum(cos, 0) / dist)

    # value for day t uses only days < t
    out = {"xborder_25km_7d": window(xb25, 7), "xborder_50km_7d": window(xb50, 7),
           "upwind_1d": window(upw, 1), "upwind_3d": window(upw, 3)}
    c_idx, d_idx = np.meshgrid(np.arange(len(grid)), np.arange(len(days)), indexing="ij")
    df = pd.DataFrame({"cell_id": grid.cell_id.to_numpy()[c_idx.ravel()],
                       "date": days[d_idx.ravel()], **{k: a.ravel() for k, a in out.items()}})
    df = df[df.date >= pd.Timestamp("2021-01-01")]
    df.to_csv(OUT / "fire_context_v4.csv", index=False)
    print(df.describe().T.round(3))
