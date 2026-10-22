"""Join features onto data/v4/samples.csv using ONLY information available before the sample day.

- weather: ERA5-Land daily, lagged to t-1, plus 7/30-day antecedent windows ending at t-1
- vegetation / LST / SAR: previous calendar month composite
- land cover cropland fraction, night lights: previous year
- fire history: fire cell-days strictly before t (same cell 365 d, 3x3 neighbourhood 7/30 d)
- static: terrain, WorldCover fractions, population, infrastructure, protected-area / reserve-forest / tea edges
- anomalies vs each cell's 2021-22 calendar-month mean; cross-border and upwind fire context (fire_context_v4.py)

Run from repo root after the exports are in data/v4/:  python scripts/build_features_v4.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import END, HISTORY_START, OUT, neighbours  # noqa: E402

DRY_MM = 1.0  # a day with < 1 mm precipitation counts as dry

FEATURE_GROUPS = {
    "weather_t1": ["t2m_c", "tmax_c", "rh", "vpd_kpa", "wind_ms", "precip_mm", "soil_moisture"],
    "antecedent": ["precip_7d", "precip_30d", "dry_days_run", "tmax_7d", "vpd_7d", "soil_moisture_7d"],
    "fire_danger": ["fwi_t1", "ffmc_t1", "dmc_t1", "dc_t1", "isi_t1", "bui_t1"],  # CEMS FWI system, day t-1
    "calendar": ["doy_sin", "doy_cos"],
    "vegetation_sar": ["ndvi_prev", "ndmi_prev", "lst_prev", "sar_vv_prev", "sar_vh_prev", "sar_ratio_prev"],
    "landscape": ["elevation", "slope", "frac_tree", "frac_shrub", "frac_grass", "frac_crop"],
    "human": ["pop_density", "frac_built", "nightlights_prev", "frac_cropland_modis_prev",
              "dist_to_railway_km", "dist_to_road_km", "dist_to_river_km"],
    "fire_history": ["fires_cell_365d", "fires_nb_7d", "fires_nb_30d"],
    "anomalies": ["ndvi_anom_prev", "ndmi_anom_prev", "lst_anom_prev", "precip_30d_anom"],
    "forest_edge": ["dist_to_protected_area_edge_km", "inside_protected_area",
                    "dist_to_reserve_forest_edge_km", "inside_reserve_forest", "dist_to_tea_estate_km"],
    "fire_context": ["xborder_25km_7d", "xborder_50km_7d", "upwind_1d", "upwind_3d"],
}
CLIM_YEARS = [2021, 2022]  # anomaly climatologies from training years only (no 2023 information)


def weather(era5):
    w = era5.sort_values(["cell_id", "date"]).reset_index(drop=True)
    t = w.temperature_2m - 273.15
    td = w.dewpoint_temperature_2m - 273.15
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = 0.6108 * np.exp(17.27 * td / (td + 237.3))
    w["t2m_c"], w["tmax_c"] = t, w.temperature_2m_max - 273.15
    w["rh"] = (100 * ea / es).clip(upper=100)
    w["vpd_kpa"] = (es - ea).clip(lower=0)
    w["wind_ms"] = np.hypot(w.u_component_of_wind_10m, w.v_component_of_wind_10m)
    w["precip_mm"] = w.total_precipitation_sum * 1000  # DAILY_AGGR daily sum, metres
    w["soil_moisture"] = w.volumetric_soil_water_layer_1

    g = w.groupby("cell_id")
    base = FEATURE_GROUPS["weather_t1"]
    lag = g[base].shift(1)  # value of day t-1 lands on day t
    lag["cell_id"] = w.cell_id
    lg = lag.groupby("cell_id")
    roll = lambda col, n, f: lg[col].transform(lambda s: getattr(s.rolling(n, min_periods=n), f)())  # noqa: E731
    out = w[["cell_id", "date"]].join(lag[base])
    out["precip_7d"] = roll("precip_mm", 7, "sum")
    out["precip_30d"] = roll("precip_mm", 30, "sum")
    out["tmax_7d"] = roll("tmax_c", 7, "max")
    out["vpd_7d"] = roll("vpd_kpa", 7, "mean")
    out["soil_moisture_7d"] = roll("soil_moisture", 7, "mean")
    wet = (lag.precip_mm >= DRY_MM) | lag.precip_mm.isna()
    run_id = wet.groupby(w.cell_id).cumsum()
    out["dry_days_run"] = (~wet).groupby([w.cell_id, run_id]).cumsum()
    # ponytail: 2-year climatology (data starts Dec 2020); extend ERA5 back for a 30-year normal
    month = out.date.dt.month
    clim = out[out.date.dt.year.isin(CLIM_YEARS)].groupby([out.cell_id, month]).precip_30d.mean()
    out["precip_30d_anom"] = out.precip_30d - clim.reindex(pd.MultiIndex.from_arrays([out.cell_id, month])).to_numpy()
    return out


def fire_history(s, cd, n_cells):
    n_days = (END - HISTORY_START).days + 1
    fires = np.zeros((n_cells, n_days), dtype=np.int32)
    fires[cd.cell_id.to_numpy(), (cd.date - HISTORY_START).dt.days.to_numpy()] = 1
    nb = neighbours(pd.read_csv(OUT / "grid_cells.csv"))
    fires_nb = np.stack([fires[ix].sum(axis=0) for ix in nb])
    # csum[:, k] = fires on days < k, so a window [d-n, d-1] = csum[d] - csum[d-n]: never includes day d
    csum = np.pad(fires.cumsum(axis=1), ((0, 0), (1, 0)))
    csum_nb = np.pad(fires_nb.cumsum(axis=1), ((0, 0), (1, 0)))
    c, d = s.cell_id.to_numpy(), (s.date - HISTORY_START).dt.days.to_numpy()
    win = lambda cs, n: cs[c, d] - cs[c, np.maximum(d - n, 0)]  # noqa: E731
    return pd.DataFrame({"fires_cell_365d": win(csum, 365), "fires_cell_7d": win(csum, 7), "fires_nb_7d": win(csum_nb, 7),
                         "fires_nb_30d": win(csum_nb, 30),
                         "history_days_observed": np.minimum(d, 365)}, index=s.index)


if __name__ == "__main__":
    s = pd.read_csv(OUT / "samples.csv", parse_dates=["date"])
    cd = pd.read_csv(OUT / "fire_celldays.csv", parse_dates=["date"])
    n_cells = len(pd.read_csv(OUT / "grid_cells.csv"))
    era5 = pd.concat(pd.read_csv(f, parse_dates=["date"]) for f in sorted(OUT.glob("era5_v4_*.csv")))
    static = pd.read_csv(OUT / "cells_static_v4.csv")
    yearly = pd.read_csv(OUT / "cells_yearly_v4.csv")
    monthly = pd.read_csv(OUT / "cells_monthly_v4.csv")
    infra = pd.read_csv(OUT / "infra_dist_v4.csv")

    s = s.merge(weather(era5), on=["cell_id", "date"], how="left")
    s = s.join(fire_history(s, cd, n_cells))

    s["prev_month"] = (s.date.dt.to_period("M") - 1).astype(str)
    monthly = monthly.rename(columns={"month": "prev_month", "ndvi": "ndvi_prev", "ndmi": "ndmi_prev",
                                      "lst_day": "lst_prev", "sar_vv": "sar_vv_prev", "sar_vh": "sar_vh_prev"})
    monthly["sar_ratio_prev"] = monthly.sar_vh_prev - monthly.sar_vv_prev  # dB difference = VH/VV ratio
    cal = monthly.prev_month.str[5:7].astype(int)
    train_rows = monthly.prev_month.str[:4].astype(int).isin(CLIM_YEARS)
    for v in ["ndvi", "ndmi", "lst"]:
        c = monthly[train_rows].groupby([monthly.cell_id, cal])[f"{v}_prev"].mean()
        monthly[f"{v}_anom_prev"] = monthly[f"{v}_prev"] - c.reindex(
            pd.MultiIndex.from_arrays([monthly.cell_id, cal])).to_numpy()
    s = s.merge(monthly, on=["cell_id", "prev_month"], how="left")

    s["prev_year"] = s.date.dt.year - 1
    yearly = yearly.rename(columns={"year": "prev_year", "nightlights": "nightlights_prev",
                                    "frac_cropland_modis": "frac_cropland_modis_prev"})
    s = s.merge(yearly, on=["cell_id", "prev_year"], how="left")
    s = s.merge(static, on="cell_id", how="left").merge(infra, on="cell_id", how="left")

    fwi = pd.read_csv(OUT / "cems_fwi_v4.csv", parse_dates=["date"])
    fwi["date"] += pd.Timedelta(days=1)  # value of day t-1 is known on day t
    fwi = fwi.rename(columns={c: f"{c}_t1" for c in ["fwi", "ffmc", "dmc", "dc", "isi", "bui"]})
    s = s.merge(fwi, on=["cell_id", "date"], how="left")
    s = s.merge(pd.read_csv(OUT / "fire_context_v4.csv", parse_dates=["date"]), on=["cell_id", "date"], how="left")

    doy = s.date.dt.dayofyear
    s["doy_sin"], s["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    s = s.drop(columns=["prev_month", "prev_year"])

    feats = [f for g in FEATURE_GROUPS.values() for f in g]
    missing = s[feats].isna().mean()
    print("missing share (top):", missing[missing > 0].sort_values(ascending=False).head(10).round(4).to_dict())
    assert missing.max() < 0.05, "a feature is >5% missing; check the exports"
    # every sample is an at-risk cell-day: no own-cell fire in the 7 days before (audit C4)
    assert (s.fires_cell_7d == 0).all(), "a sample sits inside an ongoing fire cluster"
    s.to_csv(OUT / "features_v4.csv", index=False)
    print(f"wrote {len(s)} rows, {len(feats)} features -> {OUT / 'features_v4.csv'}")
