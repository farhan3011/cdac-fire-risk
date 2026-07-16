# 🔥 Forest Fire Risk Assessment — Northeast India

[![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-orange)](https://huggingface.co/spaces/farhan3011/cdac-fire-risk)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-green)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A two-stage machine learning pipeline for forest fire susceptibility mapping in Northeast India, developed as part of a C-DAC CINE internship. The model beats a same-day meteorological baseline by **+6.7 percentage points**, and beats the actual recursive Van Wagner Fire Weather Index — evaluated directly against real fire occurrence, not just assumed — by **+33 percentage points**.

**[→ Try the live app](https://huggingface.co/spaces/farhan3011/cdac-fire-risk)**

---

## Results

| Model | ROC-AUC |
|---|---|
| Meteorological baseline (same-day FWI inputs) | 0.9105 |
| Real recursive Van Wagner FWI (validated directly on 40-cell subset) | 0.6477 |
| XGBoost V1 (weather + vegetation) | 0.9332 |
| XGBoost V2 (+ terrain + human activity) | 0.9736 |
| **XGBoost V3 (+ SAR + Jhum intensity)** | **0.9777** |

- **F1-Score:** 0.9337 (Precision 0.9159, Recall 0.9522)
- **Cross-year stability:** 0.9772 ± 0.0003 (3-fold leave-one-year-out CV)
- **Spatial generalization:** 0.9572 ROC-AUC on a fully unseen eastern region (longitude holdout), confirming the model isn't just memorizing spatial autocorrelation
- **Evaluation:** Trained on 2021–22, tested on unseen 2023 data

> The real FWI number above isn't a simplified proxy — it's the full recursive Van Wagner System (FFMC/DMC/DC/ISI/BUI/FWI) implemented from scratch and validated against actual FIRMS fire detections on a stratified 40-cell subset (Mann-Whitney p = 4.98×10⁻¹⁹⁵, point-biserial r = 0.2009). It's close to the ~0.69 global mean reported in independent literature, and on the low end expected for a tropical, human-dominated fire regime the original FWI wasn't designed for.

---

## Key Features

**Why this model is novel:**
- One of the few ML fire risk models for Northeast India that incorporates human activity features directly, rather than treating fire risk as purely weather-driven
- Jhum (shifting cultivation) intensity — a dynamic, fire-history-informed index, not a static land-cover proportion like prior regional work
- Sentinel-1 SAR backscatter (VV/VH + ratio) for pre-fire dryness detection, independent of cloud cover
- SHAP analysis confirms human-activity features (`fire_frequency_3yr`, `dist_to_railway`) rank above several weather variables — not just an afterthought
- Directly benchmarked against a from-scratch, numerically-validated implementation of the real Van Wagner FWI, not just a same-day approximation

---

## Architecture

```
User Location + Date
        │
        ▼
┌──────────────────────┐
│  Stage 1             │  Random Forest
│  Ignition Zone       │  → Infrastructure / Repeat Burn /
│  Classifier          │    Encroachment / Agricultural-Jhum / Wilderness
└──────────┬───────────┘
           │  zone class (feature)
           ▼
┌──────────────────────┐
│  Stage 2             │  XGBoost V3 (21 features)
│  Fire Risk Scorer    │  → Risk score 0–1
└──────────┬───────────┘
           │
           ▼
  Folium Heatmap (15×15 grid, ~25km resolution)
```

---

## Feature Set (V3 — 21 features)

| Category | Features |
|---|---|
| ERA5 Weather | temperature, humidity, wind_speed, precipitation |
| MODIS NDVI | ndvi_current, ndvi_anomaly |
| SRTM Terrain | elevation, slope, aspect |
| OSM Infrastructure | dist_to_railway, dist_to_river |
| Human Activity | population_density, fire_frequency_3yr, days_since_last_fire |
| Temporal | month, is_peak_season |
| SAR (Sentinel-1) | sar_vv, sar_vh, sar_vh_vv_ratio |
| Jhum | jhum_intensity |
| Stage-1 output | ignition_zone_pred |

> `is_dry_season` was engineered during preprocessing but excluded from the final trained model — flagged as an open item for a future ablation study rather than silently dropped.

---

## Data Sources

| Source | Data |
|---|---|
| ERA5 (ECMWF) | Historical weather (temperature, humidity, wind, precipitation) |
| MODIS MOD13A3 | NDVI (vegetation greenness) |
| SRTM 30m | Elevation, slope, aspect |
| OpenStreetMap | Railway, river distances |
| WorldPop | Population density |
| NASA FIRMS | Historical fire detections (2021–2023) |
| Sentinel-1 (GEE) | SAR backscatter (VV/VH polarisation + ratio) |
| Custom | Jhum cultivation intensity index (fire-history-informed, not static land-cover) |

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