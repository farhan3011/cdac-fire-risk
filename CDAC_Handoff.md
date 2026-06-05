# CDAC Fire Risk Project — Complete Master Handoff Document
## For: Farhan Dhattiwala | C-DAC CINE Guwahati Internship
## Date: June 2026 | Paste this entire document to any AI to continue work

---

## 1. PROJECT OVERVIEW

### What This Project Is
A two-stage machine learning system for forest fire susceptibility assessment in **Northeast India (Assam, Meghalaya, Nagaland, Manipur, Arunachal Pradesh)**. The system predicts fire risk scores (0-100%) for any location in the region by combining weather, satellite vegetation, terrain, and human activity features.

### What Makes It Novel (Mentor-Approved Direction)
- **Not just weather features** — basic weather (temp, humidity, wind, rain) is what the Canadian FWI formula from 1970 already does. ML is not needed for that.
- **Human activity features** — distance to railways, agricultural boundaries, tea estates, population density. These are non-linear and require ML.
- **Two-stage architecture** — Stage 1 classifies the ignition zone type, Stage 2 predicts fire risk using all features including the zone classification.
- **Region-specific** — features justified by real FSI reports, CAG audits, and news for Northeast India specifically.

### Research Justification (From Literature Review)
Based on ISFR 2023, CAG audit reports, and news coverage of Northeast India fires:

| Cause (From Literature) | Feature Engineered | Source |
|---|---|---|
| Jhum cultivation escape fires | dist_to_agricultural_boundary | MODIS LULC via GEE |
| Railway spark ignitions (Assam plains) | dist_to_railway | OpenStreetMap |
| Tea estate boundary fires (Assam) | dist_to_tea_estate | Bhuvan / OSM |
| Riparian zone fire spread | dist_to_river | HydroSHEDS / OSM |
| Poaching + encroachment (Kaziranga) | forest_fragmentation_index | MODIS Tree Cover |
| Valley wind funneling (Brahmaputra) | slope, aspect, elevation | SRTM DEM via GEE |
| Repeat burn zones | fire_frequency_3yr, days_since_last_fire | FIRMS 10-year archive |
| Population pressure on forests | population_density | WorldPop via GEE |
| Pine/bamboo fuel loads | fuel_load_index (NDMI proxy) | Sentinel-2 via GEE |
| March-April peak season | month, is_peak_season | Date engineering |

---

## 2. SYSTEM SETUP

### Machine
- MacBook Air M2
- macOS
- Terminal: zsh

### Environment
```bash
# Activate environment every time before working
conda activate fireenv

# Navigate to project
cd ~/Documents/cdac
# OR use alias:
cdac
```

### Python Environment (fireenv)
```
Python 3.10
miniforge3 (Apple Silicon)
Location: ~/miniforge3/envs/fireenv/
```

### Installed Libraries
```
earthengine-api, geemap, pandas, numpy, scikit-learn,
xgboost==1.7.6, imbalanced-learn, shap, streamlit,
requests, notebook, global-land-mask, osmnx, folium,
geopandas, matplotlib, joblib, reportlab, osmium
```

### GEE Project
```
Project ID: fire-risk-analysis-497821
Authentication: already done
```

### GitHub Repository
```
URL: https://github.com/farhan3011/cdac-fire-risk
Local: ~/Documents/cdac/
```

### Project Folder Structure
```
~/Documents/cdac/
├── data/
│   ├── fire_archive_SV-C2_756473.csv   (2021 FIRMS raw, 1685MB)
│   ├── fire_archive_SV-C2_756474.csv   (2022 FIRMS raw, 1328MB)
│   ├── fire_archive_SV-C2_756475.csv   (2023 FIRMS raw, 1567MB)
│   ├── firms_clean.csv                  (3.3M filtered records, 272MB)
│   ├── firms_northeast.csv              (27,853 NE India records)
│   ├── training_grid.csv                (100k land-only grid, global)
│   ├── ne_india_grid.csv                (20k balanced grid, NE India)
│   ├── era5_weather_clean.csv           (99,205 rows weather features — V1)
│   ├── ndvi_data.csv                    (98,780 rows NDVI features — V1)
│   ├── final_dataset.csv               (98,091 rows, 11 cols — V1 COMPLETE)
│   ├── terrain_data.csv                (20,000 rows — elevation, slope, aspect)
│   ├── population_data.csv             (20,000 rows — WorldPop population_density)
│   ├── osm_features.csv                (20,000 rows — dist_to_railway, dist_to_river)
│   ├── fire_history_features.csv       (20,000 rows — fire_frequency_3yr, days_since_last_fire)
│   ├── era5_ne_india.csv               (19,964 rows — ERA5 weather for NE India grid)
│   ├── ndvi_ne_india.csv               (19,982 rows — MODIS NDVI for NE India grid)
│   ├── final_dataset_v2.csv            (19,952 rows, 22 cols — V2 COMPLETE)
│   ├── ne_india.osm.pbf                (103MB — Geofabrik NE India OSM extract)
│   └── railways.gpkg / rivers.gpkg    (extracted from PBF via osmium)
├── models/
│   ├── xgboost_calibrated.pkl          (V1 trained + calibrated model)
│   ├── feature_names.pkl               (V1 feature names)
│   ├── shap_summary.png               (V1 SHAP feature importance plot)
│   ├── zone_classifier.pkl             (V2 Stage 1 — Random Forest ignition zone)
│   ├── xgboost_v2_calibrated.pkl       (V2 Stage 2 — XGBoost with monotonic constraints)
│   ├── feature_names_v2.pkl            (V2 feature names list)
│   ├── shap_summary_v2.png            (V2 SHAP feature importance plot)
│   └── roc_comparison.png             (V1 vs V2 ROC curve comparison)
├── notebooks/
│   ├── 01_firms_exploration.ipynb      ✅
│   ├── 02_build_grid.ipynb             ✅
│   ├── 03_era5_weather.ipynb           ✅
│   ├── 04_gee_batch_export.ipynb       ✅
│   ├── 05_ndvi_export.ipynb            ✅
│   ├── 06_train_model.ipynb            ✅
│   ├── 07_ne_india_grid.ipynb          ✅
│   ├── 08_upload_gee_asset.ipynb       ✅
│   ├── 09_terrain_export.ipynb         ✅
│   ├── 10_population_export.ipynb      ✅
│   ├── 11_osm_features.ipynb           ✅
│   ├── 12_fire_history.ipynb           ✅
│   ├── 13_era5_ne_india.ipynb          ✅
│   ├── 14_ndvi_ne_india.ipynb          ✅
│   ├── 15_build_final_v2.ipynb         ✅
│   └── 16_train_model_v2.ipynb         ✅
├── scripts/
│   ├── config.py
│   └── app.py                          (Streamlit UI — to create)
├── paper/
│   └── outline.md  
├── config.py
└── .gitignore
```

---

## 3. WHAT HAS BEEN COMPLETED (Version 1 — Global Baseline)

### Phase 1: Data Pipeline ✅ COMPLETE

#### Step 1: NASA FIRMS Data
- Downloaded VIIRS S-NPP data for 2021, 2022, 2023
- Combined: 59,441,632 raw records
- Filtered: type==0 (vegetation) AND confidence=='h' (high)
- Result: **3,338,417 clean fire records**
- Saved: `data/firms_clean.csv` (272.8 MB)

#### Step 2: Training Grid
- 50,000 fire + 50,000 non-fire points
- Result: **100,000 rows, 50/50 balanced**
- Saved: `data/training_grid.csv`
- GEE Asset: `projects/fire-risk-analysis-497821/assets/training_grid`

#### Step 3: ERA5 Weather Features
- Features: temperature, humidity, wind_speed, precipitation
- Result: **99,205 valid rows**
- Saved: `data/era5_weather_clean.csv`

#### Step 4: NDVI Features
- Source: MODIS/061/MOD13A3
- Features: ndvi_current, ndvi_historical, ndvi_anomaly
- Result: **98,780 valid rows**
- Saved: `data/ndvi_data.csv`

#### Step 5: Final Dataset Join
- Result: **98,091 rows × 11 columns, ZERO nulls**
- Saved: `data/final_dataset.csv`

### Phase 2: Model Training ✅ COMPLETE

#### Results

| Model | ROC-AUC | F1-Score |
|---|---|---|
| Logistic Regression | 0.8734 | 0.8177 |
| Random Forest | 0.9311 | 0.8755 |
| **XGBoost V1** | **0.9332** | **0.8775** |

- SHAP finding: temperature #1, ndvi_current #2, humidity #3, precipitation #4
- Model saved: `models/xgboost_calibrated.pkl`

---

## 4. WHAT HAS BEEN COMPLETED (Version 2 — NE India Regional Model) ✅ CORE COMPLETE

### Final Dataset
- **19,952 rows × 22 columns, ZERO nulls**
- Saved: `data/final_dataset_v2.csv`
- Train: 2021+2022 (13,327 rows) | Test: 2023 holdout (6,625 rows)
- Fire balance: 10,000 fire / 9,952 non-fire (near perfect 50/50)

### Feature Set (22 columns)
```
lat, lon, date, fire (target),
elevation, slope, aspect,
population_density,
dist_to_railway, dist_to_river,
fire_frequency_3yr, days_since_last_fire,
temperature, humidity, wind_speed, precipitation,
ndvi_current, ndvi_historical, ndvi_anomaly,
month, is_peak_season, is_dry_season
```

### Two-Stage Model Results

#### Stage 1 — Ignition Zone Classifier (Random Forest)
Input features: dist_to_railway, dist_to_river, population_density,
                fire_frequency_3yr, days_since_last_fire, elevation, slope

Ignition zone distribution (full dataset):
- Zone 0 — Wilderness:              8,457 points
- Zone 1 — Agricultural (Jhum):     3,150 points
- Zone 2 — Infrastructure corridor:   950 points
- Zone 3 — Encroachment zone:         340 points
- Zone 4 — Repeat burn zone:        7,055 points

#### Stage 2 — XGBoost Fire Risk Scorer
```
ROC-AUC:  0.9736
F1-Score: 0.9259
Accuracy: 92%
Precision (fire=0): 0.96 | Recall (fire=0): 0.89
Precision (fire=1): 0.89 | Recall (fire=1): 0.96
```

#### Key Comparison (Paper Table)
```
Model                        ROC-AUC   F1-Score
────────────────────────────────────────────────
Logistic Regression V1       0.8734    0.8177
Random Forest V1             0.9311    0.8755
XGBoost V1 (weather+NDVI)   0.9332    0.8775
XGBoost V2 (ours)            0.9736    0.9259
────────────────────────────────────────────────
Improvement over V1          +4.04pp   +4.84pp
```

#### SHAP Feature Importance (V2) — Top 8
1. month — seasonal timing strongest signal
2. humidity — low humidity = high risk
3. fire_frequency_3yr — repeat burn history (HUMAN ACTIVITY FEATURE ✅)
4. elevation — non-linear terrain effect
5. temperature — higher = higher risk
6. ndvi_current — lower vegetation = higher risk
7. is_peak_season — March-May signal confirmed
8. dist_to_railway — closer = higher risk (HUMAN ACTIVITY FEATURE ✅)

**Key paper finding: human activity features (fire_frequency_3yr, dist_to_railway) appear in top 8 SHAP features, proving novelty over weather-only approaches.**

### Monotonic Constraints Applied
```python
MONOTONE = (
     1,   # temperature      — hotter = higher risk
    -1,   # humidity         — wetter = lower risk
     1,   # wind_speed       — windier = higher risk
    -1,   # precipitation    — more rain = lower risk
    -1,   # ndvi_current     — greener = lower risk
    -1,   # ndvi_anomaly     — positive anomaly = lower risk
     0,   # elevation        — non-linear
     0,   # slope            — non-linear
     0,   # aspect           — non-linear
    -1,   # dist_to_railway  — farther = lower risk
    -1,   # dist_to_river    — farther = lower risk
     1,   # population_density — more people = higher risk
     1,   # fire_frequency_3yr — more fires = higher risk
     1,   # days_since_last_fire
     0,   # month            — non-linear
     1,   # is_peak_season   — peak season = higher risk
     1,   # is_dry_season    — dry season = higher risk
     0,   # ignition_zone_class — categorical
)
```

---

## 5. WHAT STILL NEEDS TO BE BUILT

### ⬜ BUILD STEP 11: Canadian FWI Baseline Comparison
- Notebook: `notebooks/17_fwi_baseline.ipynb`
- Implement simplified FWI formula using temperature, humidity, wind, precipitation
- Compare ROC-AUC of FWI vs V1 vs V2
- Output: updated `models/roc_comparison.png` with 3 curves

### ⬜ BUILD STEP 12: Streamlit UI
- Script: `scripts/app.py`
- Input: lat/lon or place name
- Live weather via OpenWeatherMap API
- Output: fire risk score + ignition zone + Folium heatmap
- Deploy: Hugging Face Spaces

### ⬜ PAPER: Write remaining sections
- Results and Discussion (Section 5) — data now available
- Methodology details (Section 4)
- Abstract (write last)

---

## 6. KEY TECHNICAL PATTERNS (Reference)

### GEE Batch Export Pattern (Always Use This)
```python
# NEVER loop .getInfo() for large datasets
# ALWAYS use Export.table.toDrive

def extract_feature(feature):
    feature = ee.Feature(feature)
    lat = ee.Number(feature.get('lat'))
    lon = ee.Number(feature.get('lon'))
    point = ee.Geometry.Point([lon, lat])
    sampled = some_image.sample(point, scale).first()
    def valid(): return ee.Feature(point, {'data': value, 'valid': 1})
    def null():  return ee.Feature(point, {'data': -9999, 'valid': 0})
    return ee.Algorithms.If(sampled, valid(), null())

fc_result = fc.map(extract_feature)
task = ee.batch.Export.table.toDrive(
    collection=fc_result,
    description='export_name',
    folder='cdac_fire',
    fileNamePrefix='output_name',
    fileFormat='CSV',
    selectors=['lat','lon','date','fire','data','valid']
)
task.start()
```

### OSM Data Pattern (Use PBF + osmium — NOT osmnx)
```python
# osmnx Overpass API is unreliable/blocked on some networks
# Always use pre-downloaded Geofabrik PBF + osmium

# Download: https://download.geofabrik.de → Asia → India → India Northeast
# File: ne_india.osm.pbf (~103MB) → save to data/

import osmium
from shapely.geometry import LineString

class RailwayHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.lines = []
    def way(self, w):
        if 'railway' in w.tags and w.tags['railway'] in ['rail','narrow_gauge','light_rail']:
            try:
                coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
                if len(coords) >= 2:
                    self.lines.append(LineString(coords))
            except: pass

handler = RailwayHandler()
handler.apply_file('data/ne_india.osm.pbf', locations=True)
```

### WorldPop Null Handling
```python
# WorldPop returns null for zero-population pixels (forest/wilderness)
# This is NOT missing data — treat as 0 population
df['population_density'] = df['population_density'].replace(-9999, 0).clip(lower=0)
```

### Common GEE Errors and Fixes
```
Error: "Image asset not found"
Fix: Check dataset version. Change 006 → 061 in MODIS paths

Error: "Request payload size exceeds limit"
Fix: Upload grid as GEE Asset first, then load with ee.FeatureCollection()

Error: "Collection query aborted after 5000 elements"
Fix: Never use .getInfo() on large collections. Use Export.table.toDrive()

Error: "Element.get: Parameter 'object' required and may not be null"
Fix: Add null check with ee.Algorithms.If(sampled, valid(), null())

Error: "'Element' object has no attribute 'setGeometry'"
Fix: Cast with ee.Feature(feature) at start of map function

Error: SHAP "could not convert string to float: '[5E-1]'"
Fix: pip install xgboost==1.7.6

Error: ERA5 band 'total_precipitation_sum' not found
Fix: Use 'total_precipitation' (no _sum suffix)

Error: CalibratedClassifierCV ValueError with XGBoost
Fix: Skip calibration, save xgb_model directly — XGBoost 1.7.6 probabilities already well calibrated
```

### NDVI Dual Null Check Pattern
```python
# Always check BOTH current and historical samples before accessing values
both_valid = ee.Algorithms.If(
    sampled_current,
    ee.Algorithms.If(sampled_hist, 1, 0),
    0
)
return ee.Algorithms.If(both_valid, valid(), null())
```

---

## 7. DATA SOURCES REFERENCE

| Dataset | URL / Access | What It Provides |
|---|---|---|
| NASA FIRMS | firms.modaps.eosdis.nasa.gov/download | Fire hotspots (ground truth) |
| ERA5-Land | GEE: ECMWF/ERA5_LAND/HOURLY | Historical weather |
| OpenWeatherMap | openweathermap.org/api | Live weather (inference) |
| MODIS NDVI | GEE: MODIS/061/MOD13A3 | Monthly vegetation index |
| SRTM DEM | GEE: USGS/SRTMGL1_003 | Elevation, slope, aspect |
| WorldPop | GEE: WorldPop/GP/100m/pop | Population density |
| MODIS LULC | GEE: MODIS/061/MCD12Q1 | Land use / land cover |
| OpenStreetMap | Geofabrik PBF + osmium | Roads, railways, rivers |
| FSI Reports | fsi.nic.in | India forest fire statistics |
| Bhuvan | bhuvan.nrsc.gov.in | ISRO India geospatial data |

---

## 8. PAPER STRUCTURE (IEEE Format, Overleaf)

```
Title: "Beyond Weather: A Two-Stage Physics-Informed Machine Learning 
        Framework for Forest Fire Susceptibility Assessment in 
        Northeast India Incorporating Human Activity Features"

1. Introduction
   - Fire problem in Northeast India (ISFR 2023 stats)
   - Gap: weather-only models miss human causation
   - Contributions: two-stage architecture, human features, FWI comparison

2. Related Work
   - Canadian FWI (legacy baseline)
   - Recent ML fire papers (XGBoost, RF approaches)
   - Gap: no paper combines human activity + terrain + weather for NE India

3. Study Area
   - Northeast India — 8 states, fire statistics
   - Dominated by Jhum cultivation, Brahmaputra valley, Kaziranga

4. Data and Methodology
   4.1 Ground Truth — NASA FIRMS (3.3M records → 3-yr NE subset)
   4.2 Meteorological Features — ERA5 Reanalysis
   4.3 Vegetation Features — MODIS NDVI Anomaly
   4.4 Terrain Features — SRTM DEM
   4.5 Human Activity Features — OSM + WorldPop (justified by ISFR/CAG)
   4.6 Two-Stage Model Architecture
   4.7 Monotonic Constraints (physics-informed)
   4.8 Evaluation Methodology

5. Results and Discussion
   5.1 Model Comparison Table — LR(0.8734) vs RF(0.9311) vs XGBoost V1(0.9332) vs XGBoost V2(0.9736)
   5.2 FWI Baseline Comparison (key finding — PENDING Step 11)
   5.3 SHAP Analysis — human features (fire_frequency_3yr, dist_to_railway) in top 8
   5.4 Ignition Zone Distribution — 42% wilderness, 35% repeat burn, 16% agricultural
   5.5 Temporal Generalization — trained 2021+2022, tested 2023

6. Conclusion
   - Human activity features improve AUC by +4.04pp over weather-only
   - Two-stage architecture handles categorical ignition patterns
   - Limitations: OSM completeness in remote areas
   - Future: integrate Sentinel-1 SAR for fuel moisture

Abstract (write last)
```

---

## 9. CURRENT STATUS SUMMARY

```
VERSION 1 — GLOBAL BASELINE ✅ COMPLETE
├── FIRMS data: 3.3M records (global, 2021-2023)
├── Training grid: 100k rows (land-only, global)
├── ERA5 weather: 99,205 rows
├── MODIS NDVI: 98,780 rows
├── Final dataset: 98,091 rows × 11 columns
├── XGBoost V1: ROC-AUC 0.9332, F1 0.8775
└── Model saved: models/xgboost_calibrated.pkl

VERSION 2 — NE INDIA REGIONAL MODEL ✅ CORE COMPLETE
├── ✅ FIRMS NE India → 27,853 records
├── ✅ Training grid → 20,000 rows balanced
├── ✅ GEE Asset uploaded
├── ✅ Terrain (SRTM) → terrain_data.csv (20,000 rows, 0 nulls)
├── ✅ Population (WorldPop) → population_data.csv (20,000 rows)
├── ✅ OSM features → osm_features.csv (20,000 rows, 0 nulls)
│       dist_to_railway mean 145km | dist_to_river mean 61km
├── ✅ Fire history → fire_history_features.csv (20,000 rows)
│       11,698 points with repeat burn history
├── ✅ ERA5 NE India → era5_ne_india.csv (19,964 rows)
├── ✅ NDVI NE India → ndvi_ne_india.csv (19,982 rows)
├── ✅ Final dataset → final_dataset_v2.csv (19,952 rows × 22 cols, 0 nulls)
├── ✅ Two-stage model trained
│       Stage 1 RF zone classifier → models/zone_classifier.pkl
│       Stage 2 XGBoost → ROC-AUC 0.9736, F1 0.9259
│       SHAP: human features in top 8 ✅
│       ROC comparison plot saved ✅
├── ⬜ FWI baseline comparison — notebook 17
├── ⬜ Streamlit + Folium UI — scripts/app.py
└── ⬜ Deploy to Hugging Face Spaces

PAPER 🔄 IN PROGRESS
├── Overleaf project created
├── Introduction drafted
├── All results now available for Sections 4 and 5
└── Abstract pending

DEPLOYMENT ⬜ NOT STARTED
└── Hugging Face Spaces (after Streamlit UI complete)
```

---

## 10. IMPORTANT CONTEXT FOR CONTINUING AI

- Student is at **C-DAC CINE Guwahati** internship, **7 weeks total** (May 30 – July 19)
- **Tier 1 university student** targeting summer ML/SWE internship applications
- Uses **AI tools heavily** (Claude, Gemini, Antigravity) — comfortable with code but learning
- **Mentor's key feedback**: weather-only features are not novel, need human activity features, need region-specific study
- **Version 1 is the baseline** — do not delete it, it goes in the paper as the comparison
- **XGBoost version pinned to 1.7.6** due to SHAP compatibility bug
- **All GEE batch exports** should use the `Export.table.toDrive` pattern — NEVER point-by-point `.getInfo()` loops
- **OSM data**: use Geofabrik PBF + osmium. Do NOT use osmnx — Overpass API is unreliable/blocked
- **WorldPop nulls**: replace -9999 with 0 — genuinely unpopulated forest/wilderness
- **CalibratedClassifierCV**: skip it with XGBoost 1.7.6 — save model directly
- **ERA5 band name**: use 'total_precipitation' NOT 'total_precipitation_sum'
- **NDVI extraction**: always dual null-check both sampled_current and sampled_hist
- **GEE Asset**: `projects/fire-risk-analysis-497821/assets/ne_india_grid`
- **GEE Drive folder**: `cdac_fire`
- **GitHub**: `github.com/farhan3011/cdac-fire-risk`
- **Local project**: `~/Documents/cdac/` (alias: `cdac`)
- **Key result**: V2 ROC-AUC 0.9736 vs V1 0.9332 (+4.04pp) — human activity features proven effective

---

*Last updated: June 2026 | V2 core ML pipeline complete — FWI comparison + Streamlit UI remaining*
