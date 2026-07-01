# 🔥 Forest Fire Risk Assessment — Northeast India

[![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-orange)](https://huggingface.co/spaces/farhan3011/cdac-fire-risk)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-green)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A two-stage machine learning pipeline for forest fire susceptibility mapping in Northeast India, developed as part of a C-DAC CINE internship. The model outperforms the Canadian Fire Weather Index (FWI) — the standard benchmark since 1970 — by **+6.7 percentage points** on unseen holdout data.

**[→ Try the live app](https://huggingface.co/spaces/farhan3011/cdac-fire-risk)**

---

## Results

| Model | ROC-AUC |
|---|---|
| FWI Baseline (Canadian, 1970) | 0.9105 |
| Logistic Regression | 0.8823 |
| XGBoost V1 | 0.9412 |
| XGBoost V2 (+ human activity) | 0.9736 |
| **XGBoost V3 (+ SAR + Jhum)** | **0.9777** |

- **F1-Score:** 0.9301  
- **Cross-year stability:** ±0.0011 std dev (leave-one-year-out CV)  
- **Evaluation:** Trained on 2021–22, tested on unseen 2023 data

---

## Key Features

**Why this model is novel:**
- First ML fire risk model for Northeast India that incorporates human activity features
- Jhum (slash-and-burn) cultivation intensity — a region-specific predictor unique to NE India
- Sentinel-1 SAR backscatter (VV/VH) for pre-fire dry condition detection
- SHAP analysis confirms human features (`fire_frequency_3yr`, `dist_to_railway`, `jhum_intensity`) are among the top predictors — not just weather

---

## Architecture

```
User Location + Date
        │
        ▼
┌──────────────────────┐
│  Stage 1             │  Random Forest
│  Ignition Zone       │  → Infrastructure / Repeat Burn /
│  Classifier          │    Encroachment / Agricultural / Wilderness
└──────────┬───────────┘
           │  zone class (feature)
           ▼
┌──────────────────────┐
│  Stage 2             │  XGBoost V3 (20 features)
│  Fire Risk Scorer    │  → Risk score 0–1
└──────────┬───────────┘
           │
           ▼
  Folium Heatmap (15×15 grid, ~25km resolution)
```

---

## Feature Set (V3 — 20 features)

| Category | Features |
|---|---|
| ERA5 Weather | temperature, humidity, wind_speed, precipitation |
| MODIS NDVI | ndvi_current, ndvi_anomaly |
| SRTM Terrain | elevation, slope, aspect |
| OSM Infrastructure | dist_to_road, dist_to_river, dist_to_settlement |
| Human Activity | dist_to_railway, population_density, fire_frequency_3yr, days_since_last_fire |
| Temporal | month, is_peak_season, is_dry_season |
| Stage-1 output | ignition_zone_class |
| SAR (Sentinel-1) | sar_vv, sar_vh |
| Jhum | jhum_intensity |

---

## Data Sources

| Source | Data |
|---|---|
| ERA5 (ECMWF) | Historical weather (temperature, humidity, wind, precipitation) |
| MODIS MOD13A3 | NDVI (vegetation greenness) |
| SRTM 30m | Elevation, slope, aspect |
| OpenStreetMap | Road, railway, river, settlement distances |
| WorldPop | Population density |
| NASA FIRMS | Historical fire locations (2018–2023) |
| Sentinel-1 (GEE) | SAR backscatter (VV/VH polarisation) |
| Custom | Jhum cultivation intensity index |

---

## Repository Structure

```
cdac-fire-risk/
├── notebooks/
│   ├── 15_build_final_v2.ipynb     # V2 feature engineering
│   ├── 16_train_model_v2.ipynb     # V2 model training + eval
│   ├── 18_sar_export.ipynb         # Sentinel-1 SAR export from GEE
│   ├── 19_jhum_detection.ipynb     # Jhum cultivation index computation
│   ├── 20_build_final_v3.ipynb     # V3 feature engineering
│   └── 21_train_model_v3.ipynb     # V3 model training + SHAP
├── scripts/
│   └── app.py                      # Streamlit app (local dev)
└── models/
    ├── shap_summary_v3.png         # SHAP feature importance plot
    ├── roc_three_way.png           # ROC curve comparison
    └── sar_distribution.png        # SAR data distribution
```

> **Note:** `data/` and `models/*.pkl` are gitignored due to size. Models are served via the Hugging Face Space.

---

## Running Locally

**1. Clone and set up environment**
```bash
git clone https://github.com/farhan3011/cdac-fire-risk
cd cdac-fire-risk
conda create -n fireenv python=3.10
conda activate fireenv
pip install streamlit xgboost==1.7.6 scikit-learn shap folium streamlit-folium pandas numpy requests
```

**2. Create config.py**
```python
OWM_API_KEY = "your_openweathermap_key"
GEE_PROJECT_ID = "your_gee_project_id"
DATA_PATH = "data/"
MODELS_PATH = "models/"
```

**3. Download models and data**  
Models are not in this repo. Download from the [Hugging Face Space](https://huggingface.co/spaces/farhan3011/cdac-fire-risk) or contact the author.

**4. Run**
```bash
streamlit run scripts/app.py
```

---

## Live Demo

The app is deployed on Hugging Face Spaces via Docker:

**[huggingface.co/spaces/farhan3011/cdac-fire-risk](https://huggingface.co/spaces/farhan3011/cdac-fire-risk)**

Enter a location in Northeast India, select a date, and the app will fetch live weather data and generate a fire risk heatmap for the surrounding 15×15 grid.

---

## Tech Stack

- **ML:** XGBoost 1.7.6, scikit-learn, SHAP
- **Data:** Google Earth Engine (SAR/NDVI export), ERA5, NASA FIRMS
- **App:** Streamlit, Folium, OpenWeatherMap API
- **Deployment:** Docker on Hugging Face Spaces, Git LFS for large models

---

## Acknowledgements

Developed at **C-DAC CINE, Guwahati** under the supervision of **Scientist Md Farukh Abudin**.  
Internship period: May 30 – July 19, 2026.

---

## License

MIT
