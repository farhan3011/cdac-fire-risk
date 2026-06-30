"""
CDAC Fire Risk Project — Streamlit UI (V3)
scripts/app.py

Run: streamlit run scripts/app.py
"""

import os
import sys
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
# PATH SETUP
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
        "❌ `config.py` not found. Run from repo root:\n\n"
        "```bash\ncd ~/Documents/cdac\nstreamlit run scripts/app.py\n```"
    )
    st.stop()

DATA_DIR   = os.path.join(REPO_ROOT, DATA_PATH.rstrip("/"))
MODELS_DIR = os.path.join(REPO_ROOT, MODELS_PATH.rstrip("/"))

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
GRID_SIZE   = 15
GRID_STEP   = 0.05
HALF_STEP   = GRID_STEP / 2
PEAK_MONTHS = {3, 4, 5}
DRY_MONTHS  = {11, 12, 1, 2, 3, 4}

ZONE_NAMES = {
    0: "Wilderness",
    1: "Agricultural / Jhum",
    2: "Infrastructure Corridor",
    3: "Encroachment Zone",
    4: "Repeat Burn Area",
}
ZONE_ICONS = {0: "🌲", 1: "🌾", 2: "🚂", 3: "🏘️", 4: "🔁"}

HIGH_THRESH   = 65
MOD_THRESH    = 35
LOWMOD_THRESH = 15

RISK_COLOURS = {
    "HIGH":     "#e63946",
    "MODERATE": "#f4a261",
    "LOW-MOD":  "#e9c46a",
    "LOW":      "#2a9d8f",
}

REFERENCE_CITIES = [
    ("Guwahati",  26.14, 91.74),
    ("Shillong",  25.58, 91.89),
    ("Imphal",    24.82, 93.95),
    ("Itanagar",  27.08, 93.61),
    ("Kohima",    25.67, 94.11),
    ("Aizawl",    23.73, 92.72),
]

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — dark forest aesthetic, amber accent, monospace data
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0f1117;
    color: #e8e8e8;
}
.stApp { background-color: #0f1117; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #161b22 !important;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] .stMarkdown p {
    color: #8b949e;
    font-size: 12px;
}

/* ── Number inputs ── */
[data-testid="stNumberInput"] input {
    background-color: #21262d !important;
    border: 1px solid #30363d !important;
    color: #e8e8e8 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 14px !important;
    border-radius: 6px !important;
}

/* ── Primary button ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #e63946 0%, #c1121f 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    border-radius: 8px !important;
    padding: 10px 0 !important;
    letter-spacing: 0.5px !important;
    transition: opacity 0.2s !important;
    box-shadow: 0 2px 12px rgba(230, 57, 70, 0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    opacity: 0.88 !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 14px 16px;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px !important;
    color: #f0f6fc !important;
}
[data-testid="stMetricLabel"] {
    font-size: 11px !important;
    color: #8b949e !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px !important;
}

/* ── Dividers ── */
hr { border-color: #21262d !important; }

/* ── Info / Warning boxes ── */
[data-testid="stInfo"] {
    background-color: #161b22;
    border: 1px solid #1f6feb;
    border-radius: 8px;
}
[data-testid="stWarning"] {
    background-color: #1a1200;
    border: 1px solid #9e6a03;
    border-radius: 8px;
}

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #e63946, #f4a261) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: #e63946 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0f1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }

/* ── Caption text ── */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #6e7681 !important;
    font-size: 12px !important;
}

/* ── Section headers ── */
.section-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #6e7681;
    margin-bottom: 8px;
    margin-top: 4px;
}

/* ── Data row ── */
.data-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 0;
    border-bottom: 1px solid #1c2128;
    font-size: 13px;
}
.data-row:last-child { border-bottom: none; }
.data-key { color: #8b949e; }
.data-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: #e8e8e8;
}

/* ── Risk gauge container ── */
.gauge-wrap {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
    text-align: center;
}
.gauge-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 48px;
    font-weight: 600;
    line-height: 1;
    margin: 8px 0 4px;
}
.gauge-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #6e7681;
}

/* ── Risk badge ── */
.risk-badge {
    display: inline-block;
    padding: 4px 16px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.8px;
    margin-top: 6px;
}

/* ── SHAP bar ── */
.shap-bar-wrap { margin: 4px 0; }
.shap-label {
    font-size: 11px;
    color: #8b949e;
    margin-bottom: 2px;
}
.shap-bar-bg {
    background: #21262d;
    border-radius: 3px;
    height: 6px;
    width: 100%;
}
.shap-bar-fill {
    height: 6px;
    border-radius: 3px;
    background: linear-gradient(90deg, #e63946, #f4a261);
}

/* ── Zone badge ── */
.zone-badge {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    color: #e8e8e8;
    margin: 4px 0;
}

/* ── Model stats strip ── */
.model-strip {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 11px;
    color: #6e7681;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.8;
}
.model-strip span { color: #f0a500; font-weight: 600; }

/* ── Season pill ── */
.season-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    margin: 2px 2px 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CACHED DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_static_data():
    terrain   = pd.read_csv(os.path.join(DATA_DIR, "terrain_data.csv"))
    pop       = pd.read_csv(os.path.join(DATA_DIR, "population_data.csv"))
    osm       = pd.read_csv(os.path.join(DATA_DIR, "osm_features.csv"))
    fire_hist = pd.read_csv(os.path.join(DATA_DIR, "fire_history_features.csv"))
    sar       = pd.read_csv(os.path.join(DATA_DIR, "sar_data_clean.csv"))
    jhum      = pd.read_csv(os.path.join(DATA_DIR, "jhum_data_clean.csv"))[["lat","lon","jhum_intensity"]]

    pop["population_density"] = pop["population_density"].replace(-9999, 0).clip(lower=0)
    fire_hist = fire_hist.groupby(["lat","lon"]).agg(
        fire_frequency_3yr=("fire_frequency_3yr","max"),
        days_since_last_fire=("days_since_last_fire","min"),
    ).reset_index()

    for d in [pop, osm, sar, jhum]:
        d = d.groupby(["lat","lon"]).first().reset_index()

    df = terrain
    for other in (pop, osm, fire_hist, sar, jhum):
        df = df.merge(other, on=["lat","lon"], how="left", suffixes=("","_dup"))
        df.drop(columns=[c for c in df.columns if c.endswith("_dup")], inplace=True)

    df.fillna({
        "elevation": 500.0, "slope": 10.0, "aspect": 180.0,
        "dist_to_railway": 50.0, "dist_to_river": 10.0,
        "population_density": 0.0, "fire_frequency_3yr": 0.0,
        "days_since_last_fire": 365.0,
        "sar_vv": -10.0, "sar_vh": -16.0, "sar_vh_vv_ratio": -6.0,
        "jhum_intensity": 0.0,
    }, inplace=True)

    coords = df[["lat","lon"]].to_numpy()
    tree   = KDTree(coords)
    return df, tree


@st.cache_data(show_spinner=False)
def load_ndvi_data():
    ndvi = pd.read_csv(os.path.join(DATA_DIR, "ndvi_ne_india.csv"))
    ndvi.columns = [c.strip().lower() for c in ndvi.columns]
    uniq = ndvi[["lat","lon"]].drop_duplicates().reset_index(drop=True)
    ndvi_tree = KDTree(uniq[["lat","lon"]].to_numpy())
    return ndvi, ndvi_tree, uniq


@st.cache_resource(show_spinner=False)
def load_models():
    stage2 = joblib.load(os.path.join(MODELS_DIR, "xgboost_v3.pkl"))
    zone   = joblib.load(os.path.join(MODELS_DIR, "zone_classifier_v3.pkl"))
    return stage2, zone

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def assign_zone(dist_railway, fire_freq, pop_density, dist_river, jhum_intensity):
    if   fire_freq      >= 5:  return 4
    elif dist_railway   < 20:  return 2
    elif jhum_intensity >= 2:  return 1
    elif pop_density    > 100: return 3
    else:                      return 0


def fetch_owm_weather(lat, lon):
    url    = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": OWM_API_KEY, "units": "metric"}
    resp   = requests.get(url, params=params, timeout=12)
    resp.raise_for_status()
    d = resp.json()
    return {
        "temperature":   float(d["main"]["temp"]),
        "humidity":      float(d["main"]["humidity"]),
        "wind_speed":    float(d["wind"]["speed"]),
        "precipitation": max(d.get("rain", {}).get("1h", 0.0) / 1000.0, 0.0),
    }


def lookup_static(lat, lon, df, tree):
    _, idx = tree.query([lat, lon])
    row    = df.iloc[idx]
    return {k: float(row.get(k, v)) for k, v in {
        "elevation": 500.0, "slope": 10.0, "aspect": 180.0,
        "dist_to_railway": 50.0, "dist_to_river": 10.0,
        "population_density": 0.0, "fire_frequency_3yr": 0.0,
        "days_since_last_fire": 365.0,
        "sar_vv": -10.0, "sar_vh": -16.0, "sar_vh_vv_ratio": -6.0,
        "jhum_intensity": 0.0,
    }.items()}


def lookup_ndvi(lat, lon, month, ndvi_df, ndvi_tree, uniq):
    _, idx = ndvi_tree.query([lat, lon])
    nr, nc = float(uniq.iloc[idx]["lat"]), float(uniq.iloc[idx]["lon"])
    sub    = ndvi_df[(ndvi_df["lat"] == nr) & (ndvi_df["lon"] == nc)]
    month_col = next((c for c in sub.columns if c.lower() == "month"), None)
    if month_col:
        filtered = sub[sub[month_col] == month]
        if len(filtered): sub = filtered
    if len(sub) == 0:
        return {"ndvi_current": 0.40, "ndvi_anomaly": 0.00}
    row = sub.iloc[0]
    cur  = next((c for c in row.index if "ndvi_current" in c.lower()), None)
    anom = next((c for c in row.index if "ndvi_anomaly" in c.lower() or "anom" in c.lower()), None)
    return {
        "ndvi_current": float(row[cur])  if cur  else 0.40,
        "ndvi_anomaly": float(row[anom]) if anom else 0.00,
    }


def build_feature_vector(weather, static, ndvi, month):
    """
    FEATURES_V3 order (21 features):
    temperature, humidity, wind_speed, precipitation,
    ndvi_current, ndvi_anomaly,
    elevation, slope, aspect,
    dist_to_railway, dist_to_river, population_density,
    fire_frequency_3yr, days_since_last_fire,
    month, is_peak_season,
    sar_vv, sar_vh, sar_vh_vv_ratio,
    jhum_intensity, ignition_zone_pred
    """
    zone = assign_zone(
        static["dist_to_railway"], static["fire_frequency_3yr"],
        static["population_density"], static["dist_to_river"],
        static["jhum_intensity"],
    )
    return [
        weather["temperature"],
        weather["humidity"],
        weather["wind_speed"],
        weather["precipitation"],
        ndvi["ndvi_current"],
        ndvi["ndvi_anomaly"],
        static["elevation"],
        static["slope"],
        static["aspect"],
        static["dist_to_railway"],
        static["dist_to_river"],
        static["population_density"],
        static["fire_frequency_3yr"],
        static["days_since_last_fire"],
        month,
        int(month in PEAK_MONTHS),
        static["sar_vv"],
        static["sar_vh"],
        static["sar_vh_vv_ratio"],
        static["jhum_intensity"],
        zone,
    ]


def predict_risk(fv, model):
    arr  = np.array(fv, dtype=np.float64).reshape(1, -1)
    prob = model.predict_proba(arr)[0][1]
    return round(float(prob) * 100, 1)


def risk_level(pct):
    if   pct >= HIGH_THRESH:   return "HIGH"
    elif pct >= MOD_THRESH:    return "MODERATE"
    elif pct >= LOWMOD_THRESH: return "LOW-MOD"
    else:                      return "LOW"

# ─────────────────────────────────────────────────────────────────────────────
# MAP BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def build_folium_map(center_lat, center_lon, grid_coords, grid_risks):
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=9,
        tiles="CartoDB DarkMatter",
    )
    for (lat, lon), pct in zip(grid_coords, grid_risks):
        level  = risk_level(pct)
        colour = RISK_COLOURS[level]
        folium.Rectangle(
            bounds=[[lat-HALF_STEP, lon-HALF_STEP],[lat+HALF_STEP, lon+HALF_STEP]],
            color=colour, fill=True, fill_color=colour,
            fill_opacity=0.60, weight=0.3,
            tooltip=f"{pct:.1f}% — {level}",
            popup=folium.Popup(
                f"<b>{pct:.1f}%</b> — {level}<br>{lat:.4f}°N, {lon:.4f}°E",
                max_width=180,
            ),
        ).add_to(m)

    folium.Marker(
        [center_lat, center_lon],
        tooltip="Query location",
        icon=folium.Icon(color="white", icon="crosshairs", prefix="fa"),
    ).add_to(m)

    legend_html = """
    <div style="position:fixed;bottom:24px;right:24px;z-index:9999;
                background:#161b22;padding:12px 16px;border-radius:10px;
                border:1px solid #30363d;font-size:12px;line-height:2;
                font-family:'Inter',sans-serif;color:#e8e8e8;">
      <b style="color:#f0a500;letter-spacing:1px;font-size:10px">FIRE RISK</b><br>
      <span style="color:#e63946">■</span>&nbsp;HIGH &nbsp;≥ 65%<br>
      <span style="color:#f4a261">■</span>&nbsp;MODERATE &nbsp;35–65%<br>
      <span style="color:#e9c46a">■</span>&nbsp;LOW-MOD &nbsp;15–35%<br>
      <span style="color:#2a9d8f">■</span>&nbsp;LOW &nbsp;< 15%
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))
    return m


def build_default_map():
    m = folium.Map(location=[25.5, 93.5], zoom_start=6, tiles="CartoDB DarkMatter")
    folium.Rectangle(
        bounds=[[21.5, 89.5],[29.5, 97.5]],
        color="#e63946", fill=True, fill_color="#e63946",
        fill_opacity=0.06, weight=2, dash_array="6 4",
        tooltip="Northeast India — model coverage",
    ).add_to(m)
    for city, lat, lon in REFERENCE_CITIES:
        folium.CircleMarker(
            location=[lat, lon], radius=4,
            color="#f0a500", fill=True, fill_color="#f0a500", fill_opacity=0.9,
            tooltip=f"{city} ({lat:.2f}°N, {lon:.2f}°E)",
        ).add_to(m)
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:10px;font-weight:600;color:#f0a500;'
                     f'white-space:nowrap;text-shadow:0 1px 3px #000">{city}</div>',
                icon_size=(80, 20), icon_anchor=(0, 0),
            ),
        ).add_to(m)
    return m

# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def render_gauge(risk_pct, level):
    colours = {
        "HIGH":     ("#e63946", "#c1121f"),
        "MODERATE": ("#f4a261", "#e76f51"),
        "LOW-MOD":  ("#e9c46a", "#f4a261"),
        "LOW":      ("#2a9d8f", "#21867a"),
    }
    c1, c2 = colours[level]
    pulse = "animation: pulse 1.8s infinite;" if level == "HIGH" else ""
    st.markdown(f"""
    <style>
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; }}
        50%       {{ opacity: 0.65; }}
    }}
    </style>
    <div class="gauge-wrap" style="border-color:{c1}33;{pulse}">
        <div class="gauge-label">FIRE RISK SCORE</div>
        <div class="gauge-score" style="color:{c1}">{risk_pct:.1f}<span style="font-size:22px;color:#6e7681">%</span></div>
        <div style="margin:10px auto;background:#21262d;border-radius:6px;height:8px;width:80%;overflow:hidden;">
            <div style="width:{min(risk_pct,100)}%;height:100%;
                        background:linear-gradient(90deg,{c1},{c2});
                        border-radius:6px;transition:width 0.8s ease;"></div>
        </div>
        <span class="risk-badge" style="background:{c1}22;color:{c1};border:1px solid {c1}55">
            {level}
        </span>
    </div>
    """, unsafe_allow_html=True)


def data_row(key, val):
    st.markdown(
        f'<div class="data-row">'
        f'<span class="data-key">{key}</span>'
        f'<span class="data-val">{val}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_label(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def shap_bar(label, value, max_val=5.0):
    pct = min(abs(value) / max_val * 100, 100)
    color = "#e63946" if value > 0 else "#2a9d8f"
    st.markdown(f"""
    <div class="shap-bar-wrap">
        <div class="shap-label">{label}</div>
        <div class="shap-bar-bg">
            <div class="shap-bar-fill" style="width:{pct}%;background:{color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NE India Fire Risk",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:4px 0 12px">
        <div style="font-size:20px;font-weight:700;color:#f0f6fc;letter-spacing:-0.3px">
            🔥 Fire Risk Assessor
        </div>
        <div style="font-size:11px;color:#6e7681;margin-top:4px">
            C-DAC CINE Guwahati &nbsp;·&nbsp; XGBoost V3
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="model-strip">AUC <span>0.9777</span> &nbsp;·&nbsp; F1 <span>0.9337</span> &nbsp;·&nbsp; Acc <span>93.3%</span><br>vs FWI baseline: <span>+6.72 pp</span> &nbsp;·&nbsp; cross-year σ <span>±0.0003</span></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-label">📍 Location</div>', unsafe_allow_html=True)

    lat_in = st.number_input(
        "Latitude (°N)",
        min_value=float(NE_INDIA_BOUNDS["lat_min"]),
        max_value=float(NE_INDIA_BOUNDS["lat_max"]),
        value=26.14, step=0.01, format="%.4f",
    )
    lon_in = st.number_input(
        "Longitude (°E)",
        min_value=float(NE_INDIA_BOUNDS["lon_min"]),
        max_value=float(NE_INDIA_BOUNDS["lon_max"]),
        value=91.74, step=0.01, format="%.4f",
    )
    st.caption("Try: Guwahati 26.14, 91.74 · Shillong 25.58, 91.89 · Imphal 24.82, 93.95")
    st.divider()

    run_btn = st.button("Assess Fire Risk", type="primary", use_container_width=True)

    st.divider()
    st.markdown("""
    <div style="font-size:11px;color:#6e7681;line-height:2">
        <b style="color:#8b949e">Grid</b>&nbsp; 15 × 15 cells · ~5.5 km/cell<br>
        <b style="color:#8b949e">Weather</b>&nbsp; Live · OpenWeatherMap<br>
        <b style="color:#8b949e">Terrain</b>&nbsp; SRTM + OSM + WorldPop<br>
        <b style="color:#8b949e">SAR</b>&nbsp; Sentinel-1 GRD (VV/VH)<br>
        <b style="color:#8b949e">Jhum</b>&nbsp; MODIS LULC time series<br>
        <b style="color:#8b949e">NDVI</b>&nbsp; MODIS MOD13A3
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:8px 0 16px">
    <div style="font-size:26px;font-weight:700;color:#f0f6fc;letter-spacing:-0.5px">
        🔥 Forest Fire Susceptibility &nbsp;<span style="color:#30363d">·</span>&nbsp; Northeast India
    </div>
    <div style="font-size:12px;color:#6e7681;margin-top:6px">
        Two-stage ML &nbsp;·&nbsp; Live weather &nbsp;·&nbsp; MODIS NDVI &nbsp;·&nbsp;
        SRTM terrain &nbsp;·&nbsp; OSM railways &nbsp;·&nbsp;
        Sentinel-1 SAR &nbsp;·&nbsp; Jhum cycle detection &nbsp;·&nbsp;
        NASA FIRMS fire history
    </div>
</div>
""", unsafe_allow_html=True)

map_col, info_col = st.columns([3, 1], gap="medium")

if "results" not in st.session_state:
    st.session_state.results = None

# ─────────────────────────────────────────────────────────────────────────────
# RUN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    bounds = NE_INDIA_BOUNDS
    if not (bounds["lat_min"] <= lat_in <= bounds["lat_max"] and
            bounds["lon_min"] <= lon_in <= bounds["lon_max"]):
        st.error(f"⚠️ ({lat_in:.4f}, {lon_in:.4f}) is outside Northeast India coverage.")
        st.stop()

    with st.spinner("Loading models and static data…"):
        static_df, static_tree   = load_static_data()
        ndvi_df, ndvi_tree, uniq = load_ndvi_data()
        model, zone_model        = load_models()

    with st.spinner("Fetching live weather…"):
        try:
            weather = fetch_owm_weather(lat_in, lon_in)
        except Exception as e:
            st.error(f"Weather fetch failed: {e}")
            st.stop()

    current_month = datetime.now().month
    month_name    = datetime.now().strftime("%B")

    half        = GRID_SIZE // 2
    grid_coords = [
        (lat_in + (i - half) * GRID_STEP, lon_in + (j - half) * GRID_STEP)
        for i in range(GRID_SIZE) for j in range(GRID_SIZE)
    ]

    with st.spinner(f"Running inference on {GRID_SIZE}×{GRID_SIZE} grid…"):
        prog       = st.progress(0.0)
        grid_risks = []
        total      = len(grid_coords)
        for step, (glat, glon) in enumerate(grid_coords):
            s = lookup_static(glat, glon, static_df, static_tree)
            n = lookup_ndvi(glat, glon, current_month, ndvi_df, ndvi_tree, uniq)
            fv = build_feature_vector(weather, s, n, current_month)
            grid_risks.append(predict_risk(fv, model))
            prog.progress((step + 1) / total)
        prog.empty()

    ci = (GRID_SIZE * GRID_SIZE) // 2
    cs = lookup_static(lat_in, lon_in, static_df, static_tree)
    cn = lookup_ndvi(lat_in, lon_in, current_month, ndvi_df, ndvi_tree, uniq)
    cz = assign_zone(
        cs["dist_to_railway"], cs["fire_frequency_3yr"],
        cs["population_density"], cs["dist_to_river"], cs["jhum_intensity"],
    )

    st.session_state.results = dict(
        lat_in=lat_in, lon_in=lon_in, weather=weather,
        current_month=current_month, month_name=month_name,
        grid_coords=grid_coords, grid_risks=grid_risks,
        centre_risk=grid_risks[ci], centre_static=cs,
        centre_ndvi=cn, centre_zone=cz,
    )

# ─────────────────────────────────────────────────────────────────────────────
# RENDER
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.results is None:
    with map_col:
        st_folium(build_default_map(), width="100%", height=540)
    with info_col:
        st.markdown("""
        <div style="background:#161b22;border:1px solid #21262d;border-radius:10px;
                    padding:20px;color:#6e7681;font-size:13px;line-height:1.8;margin-top:4px">
            Enter coordinates in the sidebar and click <b style="color:#e8e8e8">Assess Fire Risk</b> to begin.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("How it works")
        st.markdown("""
        <div style="font-size:12px;color:#8b949e;line-height:2">
            <b style="color:#e8e8e8">Stage 1</b> — Ignition zone classifier<br>
            &nbsp;&nbsp;Wilderness · Jhum · Infrastructure · Encroachment · Repeat Burn<br><br>
            <b style="color:#e8e8e8">Stage 2</b> — XGBoost V3 · 21 features<br>
            &nbsp;&nbsp;Weather + NDVI + Terrain + SAR + Jhum + Human Activity<br><br>
            <b style="color:#e8e8e8">Grid</b> — 15×15 cells around your location<br>
            &nbsp;&nbsp;Each cell colour-coded by predicted risk
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("Top SHAP features (V3)")
        for feat, val in [
            ("month", 4.1), ("days_since_last_fire", 3.8),
            ("humidity", 3.2), ("elevation", 2.9),
            ("ndvi_current", 2.4), ("fire_frequency_3yr", 2.1),
            ("sar_vh", 1.6), ("jhum_intensity", 1.3),
        ]:
            shap_bar(feat, val)

else:
    r  = st.session_state.results
    cl = risk_level(r["centre_risk"])
    arr = np.array(r["grid_risks"])
    total = len(arr)

    with map_col:
        st_folium(
            build_folium_map(r["lat_in"], r["lon_in"], r["grid_coords"], r["grid_risks"]),
            width="100%", height=540,
        )
        c1, c2, c3, c4 = st.columns(4)
        high_n    = int(np.sum(arr >= HIGH_THRESH))
        mod_n     = int(np.sum((arr >= MOD_THRESH) & (arr < HIGH_THRESH)))
        lowmod_n  = int(np.sum((arr >= LOWMOD_THRESH) & (arr < MOD_THRESH)))
        low_n     = int(np.sum(arr < LOWMOD_THRESH))

        c1.metric("🔴 HIGH",     high_n,   f"{high_n/total*100:.0f}%")
        c2.metric("🟠 MODERATE", mod_n,    f"{mod_n/total*100:.0f}%")
        c3.metric("🟡 LOW-MOD",  lowmod_n, f"{lowmod_n/total*100:.0f}%")
        c4.metric("🟢 LOW",      low_n,    f"{low_n/total*100:.0f}%")

    with info_col:
        # ── Risk gauge ──
        render_gauge(r["centre_risk"], cl)

        # ── Location ──
        section_label("Location")
        data_row("Coordinates", f"{r['lat_in']:.4f}°N, {r['lon_in']:.4f}°E")
        data_row("Month", r["month_name"])
        if r["current_month"] in PEAK_MONTHS:
            st.markdown('<span class="season-pill" style="background:#e6394622;color:#e63946;border:1px solid #e6394644">⚠️ Peak Season</span>', unsafe_allow_html=True)
        if r["current_month"] in DRY_MONTHS:
            st.markdown('<span class="season-pill" style="background:#f4a26122;color:#f4a261;border:1px solid #f4a26144">🌵 Dry Season</span>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Live weather ──
        section_label("Live Weather · OWM")
        w = r["weather"]
        data_row("Temperature", f"{w['temperature']:.1f} °C")
        data_row("Humidity",    f"{w['humidity']:.0f} %")
        data_row("Wind speed",  f"{w['wind_speed']:.1f} m/s")
        data_row("Precip.",     f"{w['precipitation']*1000:.1f} mm")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Ignition zone ──
        section_label("Ignition Zone")
        z = r["centre_zone"]
        st.markdown(
            f'<div class="zone-badge">{ZONE_ICONS[z]}&nbsp; {ZONE_NAMES[z]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Terrain & activity ──
        section_label("Terrain & Activity")
        cs = r["centre_static"]
        data_row("Elevation",      f"{cs['elevation']:.0f} m")
        data_row("Slope",          f"{cs['slope']:.1f}°")
        data_row("Dist. railway",  f"{cs['dist_to_railway']:.1f} km")
        data_row("Dist. river",    f"{cs['dist_to_river']:.1f} km")
        data_row("Pop. density",   f"{cs['population_density']:.0f} /km²")
        data_row("Fire freq 3yr",  f"{cs['fire_frequency_3yr']:.0f}")
        data_row("Days since fire",f"{cs['days_since_last_fire']:.0f}")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── SAR (new) ──
        section_label("SAR · Sentinel-1")
        data_row("VV backscatter", f"{cs['sar_vv']:.2f} dB")
        data_row("VH backscatter", f"{cs['sar_vh']:.2f} dB")
        data_row("VH/VV ratio",    f"{cs['sar_vh_vv_ratio']:.2f} dB")
        data_row("Jhum intensity", f"{cs['jhum_intensity']:.0f} / 4")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── NDVI ──
        section_label("Vegetation · MODIS NDVI")
        cn = r["centre_ndvi"]
        data_row("NDVI current", f"{cn['ndvi_current']:.3f}")
        data_row("NDVI anomaly", f"{cn['ndvi_anomaly']:.3f}")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Grid stats ──
        section_label("Grid Statistics")
        data_row("Mean risk", f"{arr.mean():.1f}%")
        data_row("Max risk",  f"{arr.max():.1f}%")
        data_row("Min risk",  f"{arr.min():.1f}%")
        data_row("Std dev",   f"{arr.std():.1f}%")