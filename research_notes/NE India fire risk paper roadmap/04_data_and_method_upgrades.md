# Data and method upgrades (web research, 2026-10-20)

## Prerequisites (they decide whether reviewers accept the paper)
- Build fire history and Jhum from data strictly before the label date, and drop detections from the same fire event.
- Same-day weather makes the task nowcasting or susceptibility. Either label it that way, or switch to predicting t+1 from data up to t.
- 50/50 balance inflates metrics, so also evaluate at the real prevalence.
- The GEE `FIRMS` collection is MODIS (MCD14DL). VIIRS data comes from the FIRMS archive download or `NASA/VIIRS/002/VNP14A1`. State which one you used.

## 1. Ready-made FWI
- **CEMS fire danger indices, historical (`cems-fire-historical-v1`).**
  - Access: EWDS, ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1. It has moved there from the CDS. Free API.
  - Coverage: 0.25° daily reanalysis, 1940 to present.
  - Indices: FWI, ISI, BUI, FFMC, DMC and DC, plus the US and Australian indices.
  - Not in the official GEE catalog (unverified). Download NetCDF for NE India 2021–23 instead.
  - Effort: 1–2 days. Feasibility: very high.
  - It also lets you validate your own Van Wagner implementation on the 40 cells.
- **GFWED (NASA MERRA-2).**
  - Access: GEE community catalog, `projects/climate-engine-pro/assets/ce-merra2_fwi-daily`.
  - Coverage: about 0.5° × 0.625°, daily, 1980 to present, with a lag of about 5 months.
  - Reference: Field et al. (2020), NHESS 20:1123.
- **GWIS.** A viewer built on CEMS. Cite it, but there is no need to use it.
- **Why this matters:** you get full-grid, all-day FWI with the same metrics as the model, and the FWI components can also be used as features. Kondylatos 2022 is the template for this kind of comparison.

## 2. Predictors

| Predictor | Source | Notes | Effort | Feasibility |
|---|---|---|---|---|
| Weather, antecedent conditions | ERA5-Land daily `ECMWF/ERA5_LAND/DAILY_AGGR` (~11 km, 1950–present) | VPD from T and dewpoint, 7/30-day precipitation, consecutive dry days, 7-day max T, lagged RH | 2–3 d | High; likely the biggest single gain |
| Soil moisture | ERA5-Land swvl1–4; SMAP L4 `NASA/SMAP/SPL4SMGP/008` (9 km, 3-hourly; v007 superseded) | | 1 d | High |
| Land surface temperature | `MODIS/061/MOD11A1` daily 1 km, MOD11A2 8-day | Use a lagged anomaly | 1 d | High (cloud gaps) |
| NDMI / NBR | S2 `COPERNICUS/S2_SR_HARMONIZED`, Landsat `LANDSAT/LC09/C02/T1_L2` | Monsoon cloud is a problem; use a pre-season Jan–Mar median. `MODIS/061/MOD09A1` 8-day NDMI anomaly is more robust | 2 d | Medium-high |
| Live fuel moisture | Rao et al. LFMC asset `users/kkraoj/lfm-mapper/...` | Western USA only; Globe-LFMC 2.0 India coverage unverified | — | Skip; use NDMI and VH/VV as proxies |
| Land cover | `ESA/WorldCover/v200` 10 m; `GOOGLE/DYNAMICWORLD/V1`; `MODIS/061/MCD12Q1` | Forest/crop/shrub fraction per cell | 1 d | High |
| India forest type | Roy/Reddy et al. 2015 vegetation type and decadal LULC 100 m, ORNL DAAC | | 1–2 d | Medium |
| Roads | OSM roads from Geofabrik NE extract; GRIP4 (gee-community-catalog.org/projects/grip/; NE India coverage unverified) | | 0.5–1 d | High |
| Night lights | `NOAA/VIIRS/DNB/ANNUAL_V22`, monthly `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | | 0.5 d | High |
| Settlement and population | GHSL `JRC/GHSL/P2023A/GHS_POP`, `GHS_BUILT_S`, `GHS_SMOD` | | 0.5 d | High |
| Burned area | `MODIS/061/MCD64A1` 500 m monthly; FireCCI51 `ESA/CCI/FireCCI/5_1` (250 m, ends 2020) | | 1 d | High |
| Jhum maps | Landsat fallow mapping 2014/16/18 (repository.ias.ac.in/140755); Das et al. 2021 DTMT 1975–2018 (>85% overall accuracy); NRSC Wastelands Atlas shifting-cultivation class on Bhuvan (download rights unverified) | Ask the authors for rasters. This removes the circularity and is a strong novelty point | 2–5 d | Medium |
| FSI fire points | fsiforestfire.gov.in/lff, SNPP-VIIRS restricted to forest; data.gov.in has only state-level counts | Point archive access unverified, probably needs a request. Good as an independent validation set | ? | Low-medium |

## 3. Labels
- **Keep VIIRS 375 m active fire.** It catches small Jhum and understory fires. MCD64A1 misses small burns, so use it as a sensitivity check (1 day).
- **Separate forest fires from agricultural or Jhum burns** (1–2 days, high feasibility):
  - mask to WorldCover tree cover, or to FSI forest cover;
  - exclude pixels that Dynamic World classifies as cropland on the fire date;
  - note that Jhum burning peaks Feb–Apr, the same as forest fires, so dates cannot separate them; state this as a limitation;
  - drop persistent and static hot spots using the FIRMS type field.
- **Report two tasks:** all vegetation fire and forest-masked fire. This works as an ablation at no extra cost.

## 4. Methodology (highest return on effort)
- **Pseudo-absences** (2–3 days):
  - draw negatives on the same dates as fires;
  - add a spatiotemporal buffer, e.g. no fire within 1 cell and ±7 days;
  - test on all cell-days or a uniform sample (prevalence probably <1%); balanced training is fine;
  - compare 2–3 negative-sampling strategies (random, buffered, environmentally stratified).
- **Spatial CV** (1–2 days):
  - use blocks larger than the autocorrelation range (1–2° or leave-one-state-out), plus a temporal split;
  - tools: sklearn GroupKFold and LeaveOneGroupOut, spatial-kfold (github.com/WalidGharianiEAGLE/spatial-kfold), and blockCV (R; Valavi et al. 2019, MEE) for block size;
  - show random CV and spatial CV side by side.
- **Metrics** (1–2 days):
  - PR-AUC / average precision at real prevalence (its baseline equals the prevalence);
  - Brier score and a reliability diagram (sklearn.calibration);
  - isotonic recalibration or the King & Zeng prior correction;
  - continuous Boyce index (Hirzel et al. 2006);
  - share of fires captured in the top 10% of area.
- **Significance tests** (1 day): DeLong (MLstatkit, or pROC::roc.test in R) and block-bootstrap 95% CIs.
- **Grouped ablation** (1–2 days): weather → +antecedent → +vegetation/SAR → +human → +fire history, plus a model with fire history dropped.
- **SHAP** (1 day): correlated features split credit, so use grouped SHAP or grouped permutation importance, check stability across folds, and use interventional TreeSHAP with a background set.
- **Forecast framing** (2 days): inputs up to t-1, target at t, and a lead-time curve for t+1, t+3 and t+7. References: Kondylatos 2022 (GRL) and Prapas 2021.

## 5. Models
- **LightGBM, CatBoost, RF and LR in one CV loop:** 0.5–1 day. Do this. Expect the tree models to land within ±0.01 AUC of each other.
- **MLP:** 0.5 day, optional.
- **LSTM on 10–30-day point sequences:** 3–5 days on Colab, worthwhile only with forecast framing.
- **ConvLSTM or U-Net datacube** (Mesogeos 1 km daily; SeasFire 0.25° 8-day): 2–4 weeks. Not needed for a 4-page InGARSS paper. NE India has only about 400 cells at 0.25°, so keep this for the journal version.

## Recommended InGARSS scope (about 6–8 weeks), in order
1. Fix leakage and use t-1 features.
2. Add ERA5-Land antecedent weather, soil moisture and LST.
3. Use full-grid CEMS FWI.
4. Use forest-masked labels.
5. Draw date-matched negatives and test at realistic prevalence.
6. Run spatial and temporal CV.
7. Report PR-AUC, Brier score and calibration, with CIs and DeLong.
8. Compare XGB, LGBM, RF, LR and FWI.
9. Run grouped ablation and grouped SHAP.

For the journal version, add an independent Jhum map, FSI validation, an LSTM, and 0.1° resolution.

## Not verified
- Whether CEMS FWI is in the official GEE catalog.
- GRIP coverage of NE India.
- NRSC download rights.
- Globe-LFMC coverage of India.
- FSI point-level data access.
