# Code and data audit of the cdac fire-risk pipeline (read-only, 2026-10-20)

Scope: notebooks/01–23, data/final_dataset_v3.csv, models/xgboost_v3.pkl, scripts/app.py. Loading the saved xgboost_v3.pkl reproduces AUC 0.9777 on 2023. The coordinator independently re-checked the items marked [verified].

## Critical
- **C1. There is no 0.25° grid of 20,000 cells.** [verified] nb07 builds the sample from two parts. The fire half is `df_ne.sample(10000)` drawn from FIRMS detections. The non-fire half is 10,000 random land points from `np.random.uniform(21.5,29.5)` and `uniform(89.5,97.5)`, filtered with `globe.is_land`. The resulting 19,952 rows have 19,952 unique lat/lon pairs. The figure "20,000 cells" comes from nb22 printing `len(ne_india_grid)`. The only 0.25° value anywhere is `GRID_RESOLUTION_DEG` in scripts/config.py, which belongs to the app heatmap. Binned at 0.25°, the points fill 1,008 of 1,024 cells, and 578 of those cells hold both fire and non-fire points.
- **C2. Most points are outside India.** Points were assigned to countries using Natural Earth low-resolution borders, so the counts are approximate (non-fire/fire):

  | Country | Non-fire | Fire |
  |---|---|---|
  | India | 3,660 | 4,715 |
  | Myanmar | 3,142 | 4,583 |
  | Bangladesh | 1,265 | 660 |
  | China | 1,312 | 4 |
  | Bhutan | 523 | 38 |

  About 46% of fire points are in Myanmar, and only about 42% of all points are in India.
- **C3. Negatives get random dates.** [verified] Non-fire dates come from `np.random.choice(pd.date_range('2021-01-01','2023-12-31'))`, with no buffer around fire locations or dates. The month-by-class table [verified] shows the two classes have very different calendars:

  | Month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Fire | 247 | 937 | 5,339 | 3,298 | 102 | 5 | 0 | 1 | 2 | 10 | 21 | 38 |
  | Non-fire | 827 | 698 | 854 | 821 | 828 | 854 | 889 | 827 | 829 | 801 | 867 | 857 |

  Single-feature AUCs on 2023: humidity 0.9155, precipitation 0.840, is_peak_season 0.798, month 0.771. Humidity alone matches the paper's meteorological baseline of 0.9105.
- **C4. The fire-history features mainly detect fires that are already burning.** nb12 uses strictly earlier days (`d < current_date` on 0.1° bins), so there is no same-day or future leakage. However, the positives are themselves FIRMS detections, so many sit inside multi-day fire clusters:
  - 14.9% of fires, versus 0.13% of non-fires, had a detection in the same bin at most 1 day earlier.
  - Median days_since_last_fire is 19 for fires and 9999 for non-fires (9999 is the "no prior fire" sentinel).
  - The sentinel appears for 65.6% of non-fires and 17.3% of fires.
  - Single-feature AUCs: days_since_last_fire 0.849, fire_frequency_3yr 0.846. An XGBoost on these two alone scores 0.917, and adding month raises it to 0.946.
  - The history is left-truncated because FIRMS starts on 2021-01-01. The sentinel rate (non-fire / fire) falls each year: 2021 0.75/0.36, 2022 0.63/0.07, 2023 0.59/0.04. In practice the "3-year" window covers 0 to 2 years.
- **C5. NDVI is taken from the following month.** [verified] nb14 uses `modis.filterDate(date, date.advance(1,'month')).first()` on MOD13A3, whose monthly composites are dated the 1st. Only 2.7% of dates fall on the 1st, so about 97% of points get the next month's (post-fire) composite. ndvi_anomaly then compares that against the 2017–2020 mean for the current month. The V1 code had this right: it used `ee.Date.fromYMD(year,month,1)`.
- **C6. Labels in the real-FWI validation are broken.** [verified] nb23 snaps every one of the 3,338,417 global firms_clean detections to the nearest of the 40 points using `tree.query`, with no `distance_upper_bound`, raw degrees as distance, and no regional filter. That is why 24.6% of cell-days are labelled fire. The 40 points are 5 fire plus 5 non-fire per zone, taken from the training samples. The FWI spin-up starts on 2022-10-01. XGBoost was never scored on these cell-days.
- **C7. The baselines are not comparable.** nb17's "FWI Formula 1970" is `ffmc = T*0.5 - H*0.3 + W*0.2 - P*10` followed by a sigmoid, i.e. a hand-weighted formula; the paper does say it is a hand-weighted baseline. V1 was trained and tested on the global dataset (nb06), not the NE one. The LR 0.8734 and RF 0.9311 figures come from nb06 on global V1, according to the handoff doc, and appear in nb17 as hard-coded strings. The tracked figures roc_comparison.png and roc_three_way.png contain a hand-drawn V1 curve, `ax.plot([0,0.2,1],[0,0.85,1])`. main.pdf Table IV does not list LR or RF.

## Major
- **M1. Stage 1 only reproduces a fixed rule.** assign_zone is a deterministic rule: railway <20 km, jhum ≥2, fire_frequency_3yr ≥3, population >100. The random forest that imitates it was fit and predicted on the full dataset, including 2023 and the spatial holdout, and it matches the rule on 100% of points. It adds no information.
- **M2. The SAR window extends past the fire.** nb18 averages Sentinel-1 over ±30 days, so post-fire passes are included. The effect is small: sar_vh AUC is 0.52.
- **M3. jhum_intensity uses current-year land cover and points the other way.** It counts MCD12Q1 cropland years over [y, y-1, y-2, y-3], and the current-year product includes data from after the sample date. It does not use FIRMS. Fire rate is 0.55 at intensity 0 and 0.13 at intensity 4 (r = -0.27). is_jhum_active is set for only 5 points.
- **M4. ERA5 is same-day.** nb13 uses the 00–24 UTC daily mean from ERA5_LAND/HOURLY. total_precipitation in ERA5-Land hourly is accumulated through the day, so the hourly averaging may have produced a malformed value.
- **M5. Evaluation design.**
  - Train 2021+2022 (13,327) and test 2023 (6,625).
  - XGBoost settings: 300 estimators, depth 6, learning rate 0.05, eval_set=test, with no early stopping and no tuning.
  - The leave-one-year-out folds include training on later years to predict 2021, and they spread by only ±0.0003.
  - The longitude holdout is lon >95.93 (the 80th percentile) with no buffer, giving 0.9572.
- **M6. Restricted to fire season, the model barely beats fire history.** On 2023 Feb–Apr (3,077 fire, 803 non-fire) the model scores 0.940, but fire_frequency_3yr alone scores 0.870 and days_since_last_fire 0.855.
- **M7. Missing standard checks.** There is no calibration (CalibratedClassifierCV is imported but never used), no confidence intervals, no DeLong test, and no RF, LightGBM or LR trained on the full feature set.
- **M8. V2 has a wrong-signed constraint.** Its monotone constraint on days_since_last_fire is +1, but the data run the other way (raw AUC 0.15).

## Minor
- SHAP cannot be re-run in fireenv because libllvmlite.dylib is missing.
- Clustered detections inflate the effective sample size.
- 48 coastal Bangladesh points were dropped because NDVI was null.
- nb16 contains a "LEAKAGE CHECK" that only prints claims, and its statement that NDVI is same-day is false.
- Notebooks may have been run out of order.

## Reproducibility and security
- **A live OpenWeatherMap API key is in public git history** at commit df4bd9f, in scripts/config.py, on origin/main (github.com/farhan3011/cdac-fire-risk). It must be revoked and replaced. The GEE project ID is also hard-coded.
- There is no requirements.txt or environment.yml. data/ and *.pkl are gitignored. paper/main.tex has been deleted from the working tree (the user says main.pdf is the current draft). The GEE assets are private.
- app.py takes static features from the nearest training point, so fire history and SAR are frozen at that point's date. It falls back to defaults such as days_since_last_fire=365 and ndvi=0.40. It uses live OpenWeatherMap weather while the model was trained on ERA5 daily means, and it converts rain with mm/1000.
