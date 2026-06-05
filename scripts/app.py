"""
CDAC Fire Risk Project — Streamlit UI
scripts/app.py

Option B: Folium heatmap grid (15×15 color-coded risk map)

Run: streamlit run scripts/app.py
"""

import os
import sys
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import requests
import folium
import streamlit as st
from streamlit_folium import st_folium
from scipy.spatial import KDTree

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATH SETUP  — works whether launched from repo root or scripts/
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)

for _p in [SCRIPT_DIR, REPO_ROOT, os.getcwd()]:
    sys.path.insert(0, _p)

try:
    from config import (
        OWM_API_KEY,
        DATA_PATH,
        MODELS_PATH,
        STAGE2_FEATURES,
        NE_INDIA_BOUNDS,
    )
except ImportError:
    st.error(
        "❌ `config.py` not found. Make sure it exists at `scripts/config.py` "
        "and run the app from the repo root:\n\n"
        "```bash\ncd ~/Documents/cdac\nstreamlit run scripts/app.py\n```"
    )
    st.stop()

DATA_DIR   = os.path.join(REPO_ROOT, DATA_PATH.rstrip("/"))
MODELS_DIR = os.path.join(REPO_ROOT, MODELS_PATH.rstrip("/"))

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
GRID_SIZE  = 15
GRID_STEP  = 0.05
HALF_STEP  = GRID_STEP / 2

PEAK_MONTHS = {3, 4, 5}
DRY_MONTHS  = {11, 12, 1, 2, 3, 4}

ZONE_NAMES = {
    0: "🌲 Wilderness",
    1: "🌾 Agricultural / Jhum",
    2: "🚂 Infrastructure Corridor",
    3: "🏘️  Encroachment Zone",
    4: "🔁 Repeat Burn Area",
}

HIGH_THRESH   = 65
MOD_THRESH    = 35
LOWMOD_THRESH = 15

RISK_COLOURS = {
    "HIGH":      "#d73027",
    "MODERATE":  "#fc8d59",
    "LOW-MOD":   "#fee08b",
    "LOW":       "#1a9850",
}

BADGE_CSS = {
    "HIGH":     "red",
    "MODERATE": "orange",
    "LOW-MOD":  "#cc8800",
    "LOW":      "green",
}

# Reference city markers for default map
REFERENCE_CITIES = [
    ("Guwahati",   26.14, 91.74),
    ("Shillong",   25.58, 91.89),
    ("Imphal",     24.82, 93.95),
    ("Itanagar",   27.08, 93.61),
    ("Kohima",     25.67, 94.11),
    ("Aizawl",     23.73, 92.72),
]

# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_static_data():
    terrain   = pd.read_csv(os.path.join(DATA_DIR, "terrain_data.csv"))
    pop       = pd.read_csv(os.path.join(DATA_DIR, "population_data.csv"))
    osm       = pd.read_csv(os.path.join(DATA_DIR, "osm_features.csv"))
    fire_hist = pd.read_csv(os.path.join(DATA_DIR, "fire_history_features.csv"))

    # WorldPop: -9999 = genuinely unpopulated forest/wilderness, NOT missing
    pop["population_density"] = (
        pop["population_density"].replace(-9999, 0).clip(lower=0)
    )

    # FIX: fire_history has multiple dates per lat/lon — deduplicate to avoid
    # row explosion during merge. Take max frequency and min days_since.
    fire_hist = fire_hist.groupby(["lat", "lon"]).agg(
        fire_frequency_3yr   = ("fire_frequency_3yr",   "max"),
        days_since_last_fire = ("days_since_last_fire", "min"),
    ).reset_index()

    # Also deduplicate pop and osm just in case
    pop = pop.groupby(["lat", "lon"]).first().reset_index()
    osm = osm.groupby(["lat", "lon"]).first().reset_index()

    df = terrain
    for other in (pop, osm, fire_hist):
        df = df.merge(other, on=["lat", "lon"], how="left", suffixes=("", "_dup"))
        dup_cols = [c for c in df.columns if c.endswith("_dup")]
        df.drop(columns=dup_cols, inplace=True)

    df.fillna({
        "elevation":            500.0,
        "slope":                 10.0,
        "aspect":               180.0,
        "dist_to_railway":       50.0,
        "dist_to_river":         10.0,
        "population_density":     0.0,
        "fire_frequency_3yr":     0.0,
        "days_since_last_fire": 365.0,
    }, inplace=True)

    coords = df[["lat", "lon"]].to_numpy()
    tree   = KDTree(coords)
    return df, tree


@st.cache_data(show_spinner=False)
def load_ndvi_data():
    ndvi = pd.read_csv(os.path.join(DATA_DIR, "ndvi_ne_india.csv"))
    ndvi.columns = [c.strip().lower() for c in ndvi.columns]
    uniq = ndvi[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    ndvi_tree = KDTree(uniq[["lat", "lon"]].to_numpy())
    return ndvi, ndvi_tree, uniq


@st.cache_resource(show_spinner=False)
def load_models():
    stage2 = joblib.load(os.path.join(MODELS_DIR, "xgboost_v2_calibrated.pkl"))
    zone   = joblib.load(os.path.join(MODELS_DIR, "zone_classifier.pkl"))
    return stage2, zone


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def assign_zone(dist_to_railway, fire_frequency_3yr, population_density, dist_to_river):
    """
    Rule-based ignition zone assignment.
    MUST match training logic in notebook 16 exactly — order and thresholds.
    """
    if   fire_frequency_3yr >= 5:                              return 4  # repeat burn
    elif dist_to_railway    < 10:                              return 2  # infrastructure
    elif population_density >  2 and dist_to_river < 5:       return 3  # encroachment
    elif dist_to_river      <  3:                              return 1  # agricultural/Jhum
    else:                                                      return 0  # wilderness


def fetch_owm_weather(lat: float, lon: float) -> dict:
    """
    Fetch live weather from OpenWeatherMap.
    Units normalised to match ERA5 training data:
      temperature  → °C      (units=metric)
      humidity     → %
      wind_speed   → m/s     (units=metric)
      precipitation→ metres  (OWM gives mm/h → ÷1000, clipped to 0)
    """
    url    = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OWM_API_KEY, "units": "metric"}
    resp   = requests.get(url, params=params, timeout=12)
    resp.raise_for_status()
    d = resp.json()

    rain_mm = d.get("rain", {}).get("1h", 0.0)

    return {
        "temperature":   float(d["main"]["temp"]),
        "humidity":      float(d["main"]["humidity"]),
        "wind_speed":    float(d["wind"]["speed"]),
        # mm → metres to match ERA5 scale; clip to 0 to avoid negatives
        "precipitation": max(rain_mm / 1000.0, 0.0),
    }


def lookup_static(lat: float, lon: float, df: pd.DataFrame, tree: KDTree) -> dict:
    """Return terrain + OSM + fire-history features for the nearest stored point."""
    _, idx = tree.query([lat, lon])
    row    = df.iloc[idx]
    return {
        "elevation":            float(row.get("elevation",            500.0)),
        "slope":                float(row.get("slope",                 10.0)),
        "aspect":               float(row.get("aspect",               180.0)),
        "dist_to_railway":      float(row.get("dist_to_railway",       50.0)),
        "dist_to_river":        float(row.get("dist_to_river",         10.0)),
        "population_density":   float(row.get("population_density",     0.0)),
        "fire_frequency_3yr":   float(row.get("fire_frequency_3yr",     0.0)),
        # Cap at 3650 days (10 years) — training used 9999 for "never burned"
        # but values beyond 10 years add no additional signal
        "days_since_last_fire": min(float(row.get("days_since_last_fire", 365.0)), 9999.0),
    }


def lookup_ndvi(
    lat: float, lon: float, month: int,
    ndvi_df: pd.DataFrame, ndvi_tree: KDTree, uniq: pd.DataFrame
) -> dict:
    """Return NDVI features for the nearest stored point, filtered to current month."""
    _, idx = ndvi_tree.query([lat, lon])
    nr, nc = float(uniq.iloc[idx]["lat"]), float(uniq.iloc[idx]["lon"])

    sub = ndvi_df[(ndvi_df["lat"] == nr) & (ndvi_df["lon"] == nc)]

    month_col = next((c for c in sub.columns if c.lower() == "month"), None)
    if month_col:
        filtered = sub[sub[month_col] == month]
        if len(filtered):
            sub = filtered

    if len(sub) == 0:
        return {"ndvi_current": 0.40, "ndvi_anomaly": 0.00}

    row = sub.iloc[0]
    ndvi_cur_col  = next((c for c in row.index if "ndvi_current"  in c.lower()), None)
    ndvi_anom_col = next((c for c in row.index if "ndvi_anomaly"  in c.lower()
                                                or "anom"         in c.lower()), None)

    return {
        "ndvi_current": float(row[ndvi_cur_col])  if ndvi_cur_col  else 0.40,
        "ndvi_anomaly": float(row[ndvi_anom_col]) if ndvi_anom_col else 0.00,
    }


def build_feature_vector(weather: dict, static: dict, ndvi: dict, month: int) -> list:
    """
    Assemble features in EXACT STAGE2_FEATURES order:
    temperature, humidity, wind_speed, precipitation,
    ndvi_current, ndvi_anomaly,
    elevation, slope, aspect,
    dist_to_railway, dist_to_river, population_density,
    fire_frequency_3yr, days_since_last_fire,
    month, is_peak_season, is_dry_season,
    ignition_zone_class
    """
    zone = assign_zone(
        static["dist_to_railway"],
        static["fire_frequency_3yr"],
        static["population_density"],
        static["dist_to_river"],
    )
    return [
        weather["temperature"],             # 0  temperature
        weather["humidity"],                # 1  humidity
        weather["wind_speed"],              # 2  wind_speed
        weather["precipitation"],           # 3  precipitation
        ndvi["ndvi_current"],               # 4  ndvi_current
        ndvi["ndvi_anomaly"],               # 5  ndvi_anomaly
        static["elevation"],                # 6  elevation
        static["slope"],                    # 7  slope
        static["aspect"],                   # 8  aspect
        static["dist_to_railway"],          # 9  dist_to_railway
        static["dist_to_river"],            # 10 dist_to_river
        static["population_density"],       # 11 population_density
        static["fire_frequency_3yr"],       # 12 fire_frequency_3yr
        static["days_since_last_fire"],     # 13 days_since_last_fire
        month,                              # 14 month
        int(month in PEAK_MONTHS),          # 15 is_peak_season
        int(month in DRY_MONTHS),           # 16 is_dry_season
        zone,                               # 17 ignition_zone_class
    ]


def predict_risk(fv: list, model) -> float:
    """Return fire risk as percentage (0–100)."""
    arr  = np.array(fv, dtype=np.float64).reshape(1, -1)
    prob = model.predict_proba(arr)[0][1]
    return round(float(prob) * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
# RISK HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def risk_level(pct: float) -> str:
    if   pct >= HIGH_THRESH:   return "HIGH"
    elif pct >= MOD_THRESH:    return "MODERATE"
    elif pct >= LOWMOD_THRESH: return "LOW-MOD"
    else:                      return "LOW"


def risk_emoji(level: str) -> str:
    return {"HIGH": "🔴", "MODERATE": "🟠", "LOW-MOD": "🟡", "LOW": "🟢"}.get(level, "⚪")


# ─────────────────────────────────────────────────────────────────────────────
# FOLIUM MAP BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_folium_map(
    center_lat: float,
    center_lon: float,
    grid_coords: list,
    grid_risks:  list,
) -> folium.Map:
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=9,
        tiles="CartoDB positron",
    )

    for (lat, lon), pct in zip(grid_coords, grid_risks):
        level   = risk_level(pct)
        colour  = RISK_COLOURS[level]
        tooltip = f"{pct:.1f}% — {level} ({lat:.3f}°N, {lon:.3f}°E)"
        popup   = folium.Popup(
            f"<b>Risk:</b> {pct:.1f}%<br>"
            f"<b>Level:</b> {level}<br>"
            f"<b>Lat:</b> {lat:.4f} &nbsp; <b>Lon:</b> {lon:.4f}",
            max_width=200,
        )
        folium.Rectangle(
            bounds=[
                [lat - HALF_STEP, lon - HALF_STEP],
                [lat + HALF_STEP, lon + HALF_STEP],
            ],
            color=colour,
            fill=True,
            fill_color=colour,
            fill_opacity=0.55,
            weight=0.4,
            tooltip=tooltip,
            popup=popup,
        ).add_to(m)

    # Query-point marker
    folium.Marker(
        [center_lat, center_lon],
        tooltip="Query location",
        popup="Query location",
        icon=folium.Icon(color="black", icon="map-pin", prefix="fa"),
    ).add_to(m)

    # Legend
    legend_html = """
    <div style="position:fixed;bottom:30px;right:30px;z-index:9999;
                background:white;padding:12px 16px;border-radius:8px;
                border:1px solid #ccc;font-size:13px;line-height:1.8;">
      <b>Fire Risk</b><br>
      <span style="background:#d73027;padding:2px 10px;border-radius:3px;color:#fff">■</span>&nbsp;HIGH ≥ 65%<br>
      <span style="background:#fc8d59;padding:2px 10px;border-radius:3px;color:#fff">■</span>&nbsp;MODERATE 35–65%<br>
      <span style="background:#fee08b;padding:2px 10px;border-radius:3px;color:#000">■</span>&nbsp;LOW-MOD 15–35%<br>
      <span style="background:#1a9850;padding:2px 10px;border-radius:3px;color:#fff">■</span>&nbsp;LOW &lt; 15%<br>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def build_default_map() -> folium.Map:
    """Overview map shown before any query is run."""
    m = folium.Map(location=[25.5, 93.5], zoom_start=6, tiles="CartoDB positron")

    # Coverage bounding box
    folium.Rectangle(
        bounds=[[21.5, 89.5], [29.5, 97.5]],
        color="#d73027", fill=True, fill_color="#d73027",
        fill_opacity=0.06, weight=2, dash_array="6 4",
        tooltip="Northeast India — model coverage area",
    ).add_to(m)

    # Reference city markers
    for city, lat, lon in REFERENCE_CITIES:
        folium.CircleMarker(
            location=[lat, lon],
            radius=5,
            color="#333",
            fill=True,
            fill_color="#333",
            fill_opacity=0.8,
            tooltip=f"{city} ({lat:.2f}°N, {lon:.2f}°E)",
        ).add_to(m)
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:11px;font-weight:600;'
                     f'color:#222;white-space:nowrap;">{city}</div>',
                icon_size=(80, 20),
                icon_anchor=(0, 0),
            ),
        ).add_to(m)

    return m


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NE India Fire Risk Assessor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔥 Fire Risk Assessor")
    st.caption("C-DAC CINE Guwahati Internship · XGBoost V2 · AUC 0.9736")
    st.divider()

    st.markdown("#### 📍 Location")
    lat_in = st.number_input(
        "Latitude (°N)",
        min_value=float(NE_INDIA_BOUNDS["lat_min"]),
        max_value=float(NE_INDIA_BOUNDS["lat_max"]),
        value=26.14,
        step=0.01,
        format="%.4f",
        help="Coverage: 21.5°N – 29.5°N",
    )
    lon_in = st.number_input(
        "Longitude (°E)",
        min_value=float(NE_INDIA_BOUNDS["lon_min"]),
        max_value=float(NE_INDIA_BOUNDS["lon_max"]),
        value=91.74,
        step=0.01,
        format="%.4f",
        help="Coverage: 89.5°E – 97.5°E",
    )

    st.caption(
        "📌 Try: Guwahati 26.14, 91.74 · "
        "Shillong 25.58, 91.89 · "
        "Imphal 24.82, 93.95"
    )
    st.divider()

    run_btn = st.button("🔍  Assess Fire Risk", type="primary", use_container_width=True)

    st.divider()
    st.markdown(
        "**Grid:** 15 × 15 cells · ~5.5 km/cell  \n"
        "**Weather:** Live via OpenWeatherMap  \n"
        "**Terrain:** Stored SRTM + OSM + WorldPop  \n"
        "**NDVI:** Stored MODIS MOD13A3"
    )
    st.divider()
    st.markdown(
        "**Model:** XGBoost V2 (two-stage)  \n"
        "ROC-AUC `0.9736` · F1 `0.9259`  \n"
        "vs FWI baseline: `+6.31 pp`  \n"
        "Cross-year std: `±0.0014`"
    )

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 🔥 Forest Fire Susceptibility · Northeast India")
st.caption(
    "Two-stage ML system combining live weather · MODIS NDVI · SRTM terrain · "
    "OSM railways & rivers · WorldPop density · NASA FIRMS fire history"
)

map_col, info_col = st.columns([3, 1], gap="medium")

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

# ─────────────────────────────────────────────────────────────────────────────
# RUN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    bounds = NE_INDIA_BOUNDS
    if not (bounds["lat_min"] <= lat_in <= bounds["lat_max"] and
            bounds["lon_min"] <= lon_in <= bounds["lon_max"]):
        st.error(
            f"⚠️ Location ({lat_in:.4f}, {lon_in:.4f}) is outside Northeast India "
            f"coverage (Lat {bounds['lat_min']}–{bounds['lat_max']}, "
            f"Lon {bounds['lon_min']}–{bounds['lon_max']})."
        )
        st.stop()

    with st.spinner("Loading models and static data…"):
        static_df, static_tree   = load_static_data()
        ndvi_df, ndvi_tree, uniq = load_ndvi_data()
        model, zone_model        = load_models()

    with st.spinner("Fetching live weather from OpenWeatherMap…"):
        try:
            weather = fetch_owm_weather(lat_in, lon_in)
        except requests.exceptions.HTTPError as e:
            st.error(f"OpenWeatherMap API error: {e}. Check OWM_API_KEY in config.py.")
            st.stop()
        except Exception as e:
            st.error(f"Weather fetch failed: {e}")
            st.stop()

    current_month = datetime.now().month
    month_name    = datetime.now().strftime("%B")

    half      = GRID_SIZE // 2
    grid_lats = [lat_in + (i - half) * GRID_STEP for i in range(GRID_SIZE)]
    grid_lons = [lon_in + (j - half) * GRID_STEP for j in range(GRID_SIZE)]
    grid_coords = [(lat, lon) for lat in grid_lats for lon in grid_lons]

    with st.spinner(f"Predicting risk for {GRID_SIZE}×{GRID_SIZE} = {GRID_SIZE**2} cells…"):
        prog = st.progress(0.0, text="Running inference…")
        grid_risks = []
        total = len(grid_coords)

        for step, (glat, glon) in enumerate(grid_coords):
            s_feats = lookup_static(glat, glon, static_df, static_tree)
            n_feats = lookup_ndvi(glat, glon, current_month, ndvi_df, ndvi_tree, uniq)
            fv      = build_feature_vector(weather, s_feats, n_feats, current_month)
            pct     = predict_risk(fv, model)
            grid_risks.append(pct)
            prog.progress((step + 1) / total, text=f"Cell {step+1}/{total}")

        prog.empty()

    centre_idx    = (GRID_SIZE * GRID_SIZE) // 2
    centre_static = lookup_static(lat_in, lon_in, static_df, static_tree)
    centre_ndvi   = lookup_ndvi(lat_in, lon_in, current_month, ndvi_df, ndvi_tree, uniq)
    centre_zone   = assign_zone(
        centre_static["dist_to_railway"],
        centre_static["fire_frequency_3yr"],
        centre_static["population_density"],
        centre_static["dist_to_river"],
    )

    st.session_state.results = {
        "lat_in":        lat_in,
        "lon_in":        lon_in,
        "weather":       weather,
        "current_month": current_month,
        "month_name":    month_name,
        "grid_coords":   grid_coords,
        "grid_risks":    grid_risks,
        "centre_risk":   grid_risks[centre_idx],
        "centre_static": centre_static,
        "centre_ndvi":   centre_ndvi,
        "centre_zone":   centre_zone,
    }

# ─────────────────────────────────────────────────────────────────────────────
# RENDER
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.results is None:
    with map_col:
        st_folium(build_default_map(), width="100%", height=540)

    with info_col:
        st.info("Enter coordinates in the sidebar and click **Assess Fire Risk** to begin.")
        st.markdown("#### How it works")
        st.markdown(
            """
1. **Stage 1** — Rule-based ignition zone classifier  
   (Wilderness · Jhum · Infrastructure · Encroachment · Repeat Burn)

2. **Stage 2** — XGBoost trained on 18 features  
   Weather + NDVI + Terrain + Human Activity

3. **Grid** — 15 × 15 risk map drawn around your location  
   Each cell colour-coded green → red

**Top SHAP features:**  
`month` → `humidity` → `fire_frequency_3yr` → `elevation`  
→ `temperature` → `ndvi_current` → `is_peak_season`  
→ **`dist_to_railway`** ← human activity in top 8 ✅
            """
        )

else:
    r             = st.session_state.results
    lat_in        = r["lat_in"]
    lon_in        = r["lon_in"]
    weather       = r["weather"]
    current_month = r["current_month"]
    month_name    = r["month_name"]
    grid_coords   = r["grid_coords"]
    grid_risks    = r["grid_risks"]
    centre_risk   = r["centre_risk"]
    centre_static = r["centre_static"]
    centre_ndvi   = r["centre_ndvi"]
    centre_zone   = r["centre_zone"]
    centre_level  = risk_level(centre_risk)

    arr           = np.array(grid_risks)
    total         = len(grid_risks)
    high_cells    = int(np.sum(arr >= HIGH_THRESH))
    mod_cells     = int(np.sum((arr >= MOD_THRESH) & (arr < HIGH_THRESH)))
    low_mod_cells = int(np.sum((arr >= LOWMOD_THRESH) & (arr < MOD_THRESH)))
    low_cells     = int(np.sum(arr < LOWMOD_THRESH))

    with map_col:
        folium_map = build_folium_map(lat_in, lon_in, grid_coords, grid_risks)
        st_folium(folium_map, width="100%", height=540)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🔴 HIGH",     high_cells,    f"{high_cells/total*100:.0f}%")
        c2.metric("🟠 MODERATE", mod_cells,     f"{mod_cells/total*100:.0f}%")
        c3.metric("🟡 LOW-MOD",  low_mod_cells, f"{low_mod_cells/total*100:.0f}%")
        c4.metric("🟢 LOW",      low_cells,     f"{low_cells/total*100:.0f}%")

    with info_col:
        badge_color = BADGE_CSS[centre_level]
        st.markdown(f"### {risk_emoji(centre_level)} Query-Point Risk")
        st.metric(label="Fire Risk Score", value=f"{centre_risk:.1f}%")
        st.markdown(
            f"<span style='background:{badge_color};color:white;"
            f"padding:3px 12px;border-radius:12px;font-weight:700;"
            f"font-size:14px'>{centre_level}</span>",
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("**📍 Location**")
        st.markdown(f"`{lat_in:.4f}°N, {lon_in:.4f}°E`")
        st.markdown(f"Month: **{month_name}**")
        if current_month in PEAK_MONTHS:
            st.warning("⚠️ Peak fire season (Mar–May)")
        if current_month in DRY_MONTHS:
            st.info("🌵 Dry season active")
        st.divider()

        st.markdown("**🌤️ Live Weather (OWM)**")
        w1, w2 = st.columns(2)
        w1.markdown(f"🌡️ `{weather['temperature']:.1f}°C`")
        w2.markdown(f"💧 `{weather['humidity']:.0f}%`")
        w3, w4 = st.columns(2)
        w3.markdown(f"💨 `{weather['wind_speed']:.1f} m/s`")
        w4.markdown(f"🌧️ `{weather['precipitation']*1000:.1f} mm`")
        st.divider()

        st.markdown("**🗺️ Ignition Zone**")
        st.markdown(ZONE_NAMES[centre_zone])
        st.divider()

        st.markdown("**🏔️ Terrain & Activity**")
        st.markdown(
            f"Elevation: `{centre_static['elevation']:.0f} m`  \n"
            f"Slope: `{centre_static['slope']:.1f}°`  \n"
            f"Dist. railway: `{centre_static['dist_to_railway']:.1f} km`  \n"
            f"Dist. river: `{centre_static['dist_to_river']:.1f} km`  \n"
            f"Pop. density: `{centre_static['population_density']:.0f} /km²`  \n"
            f"Fire freq 3yr: `{centre_static['fire_frequency_3yr']:.0f}`  \n"
            f"Days since fire: `{centre_static['days_since_last_fire']:.0f}`"
        )
        st.divider()

        st.markdown("**🌿 Vegetation (NDVI)**")
        st.markdown(
            f"Current: `{centre_ndvi['ndvi_current']:.3f}`  \n"
            f"Anomaly: `{centre_ndvi['ndvi_anomaly']:.3f}`"
        )
        st.divider()

        st.markdown("**📊 Grid Statistics**")
        st.markdown(
            f"Mean risk: `{arr.mean():.1f}%`  \n"
            f"Max risk: `{arr.max():.1f}%`  \n"
            f"Min risk: `{arr.min():.1f}%`  \n"
            f"Std: `{arr.std():.1f}%`"
        )