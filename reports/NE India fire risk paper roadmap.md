# Rebuild the dataset, then publish at InGARSS

The work can be published, but not with the numbers in the current draft. The topic, the region, the Google Earth Engine pipeline and the deployed app are a good foundation. The draft's headline results (ROC-AUC 0.9777, the 0.6477 "real FWI" score, and the roughly 33-point gap between them) come from a dataset and an evaluation design that inflate performance, and an experienced InGARSS or IGARSS reviewer will find these problems: negatives get random dates, so season alone separates the classes; positives are taken from inside multi-day fire clusters, so the fire-history features mostly re-detect fires that are already burning; about 46% of fire points are in Myanmar; and the labels in the FWI validation were built from global detections. None of this is misconduct, and all of it can be fixed. Rebuilding the dataset honestly and re-running a defensible evaluation takes about **6–10 weeks of focused work**. That makes **InGARSS 2027 (deadline expected around June–July 2027) a comfortable primary target**. **IGARSS 2027 (4-page paper due about 10 January 2027) is a stretch** that works only if the rebuild starts this week. After either one, the natural next step is an extended IEEE JSTARS paper (InGARSS invites these) or an MDPI journal. Nobody knows the AUC after the fixes, and the paper should not be built around one. Build it around three findings that hold up whatever the number turns out to be: the gain (or loss) over CEMS FWI scored on the same samples, a grouped feature ablation, and how much random cross-validation inflates results compared with spatial cross-validation. **Do one thing today, before any of this: a live OpenWeatherMap API key is in the public git history** of github.com/farhan3011/cdac-fire-risk (commit `df4bd9f`, `scripts/config.py`). Revoke it in your OpenWeatherMap dashboard and issue a new one. Scrubbing git history does not help once a key has been public, because clones and caches already have it.

> **Security action, before anything else.** The audit found a live OpenWeatherMap key in `scripts/config.py`, in commit `df4bd9f` on `origin/main` ([repo](https://github.com/farhan3011/cdac-fire-risk)). (1) Revoke it at OpenWeatherMap. (2) Put the new key in an environment variable or an untracked `.env` file, and add that file to `.gitignore`. (3) Your GEE project ID is also hard-coded in the same file. Moving it out is good practice, but it is not a secret the way an API key is. (Source: `research_notes/.../02_code_audit.md`, "Reproducibility and security".)

## Seven code and data problems inflate the reported numbers

The audit (read-only, 20 Oct 2026) reproduced AUC 0.9777 on 2023 from `models/xgboost_v3.pkl`, so the number is real *for this dataset*. The problem is what the dataset measures. Several findings were re-checked independently by the coordinator, and those are marked ✔ below. Where the synthesis plan and the raw audit differ, this report follows the synthesis plan's corrected framing, especially on C4 and C7.

The most damaging finding is **C3**. Fires are concentrated in the dry season (**5,339 in March and 3,298 in April, but only 0–10 per month from June to October**), while non-fire samples were given uniformly random dates (**698–889 every month**). A classifier can therefore score highly just by recognising pre-monsoon weather. **Humidity alone scores AUC 0.916 on 2023**, about the same as the draft's meteorological baseline of 0.9105. The second is **C4**. The code is careful here: nb12 uses only strictly earlier days (`d < current_date`), so this is *not* same-day or future leakage. However, positives are FIRMS detections, and many of them sit inside multi-day fire clusters. **14.9% of fires (against 0.13% of non-fires) had a detection in the same 0.1° bin at most one day earlier.** `days_since_last_fire` plus `fire_frequency_3yr` alone give **AUC 0.917**, so the model's top "human-activity" predictors are mostly re-detecting fires that are already burning. Two further points:

- FIRMS history starts on 2021-01-01, so the "3-year" window actually covers 0–2 years.
- Restricted to the 2023 fire season (Feb–Apr), the full model scores 0.940, against **0.870 for `fire_frequency_3yr` alone** (M6).

| # | Issue | Evidence (notebook, measured value) | Fix |
|---|---|---|---|
| C1 ✔ | **There is no "0.25° grid of 20,000 cells."** | nb07 draws 10k FIRMS fire points (`df_ne.sample(10000)`) and 10k uniform random land points (`np.random.uniform(21.5,29.5)`, `(89.5,97.5)`). This gives 19,952 rows with 19,952 unique coordinates. "20,000" is just `len(ne_india_grid)` printed in nb22. The only 0.25° setting is the app heatmap's `GRID_RESOLUTION_DEG`. | Describe it as a point sample, or (better) rebuild on a real grid (A1). |
| C2 | **Most points are outside India.** | A Natural Earth country join gives fire points: India 4,715, Myanmar 4,583, Bangladesh 660. Only about 42% of all points are in India, and about 46% of fire points are in Myanmar. | Mask to the 8 NE states, which matches the title, or retitle the study area "NE India and adjoining Indo-Burma region". |
| C3 ✔ | **Negatives have random dates, so season separates the classes.** | The month-by-class table above. Single-feature AUCs on 2023: humidity 0.9155, precipitation 0.840, `is_peak_season` 0.798, month 0.771. | Draw negatives on the same dates as fires, with a spatio-temporal buffer. Evaluate at the real prevalence. |
| C4 | **Fire-history features mostly re-detect fires already burning.** The cause is how positives are defined, not a code bug. | nb12 itself is correct (`d < current_date`). 14.9% of fires had a prior-day detection in the same bin. Median `days_since_last_fire` is 19 for fires and 9999 (the sentinel) for non-fires. History-only XGBoost scores 0.917, or 0.946 with month added. The sentinel rate falls every year (non-fire/fire: 2021 0.75/0.36, 2023 0.59/0.04). | Collapse detections into fire events and use event onset as the positive, or exclude the same event / the last *k* days from history. Use a pre-2021 FIRMS archive. Report results with and without history. |
| C5 ✔ | **NDVI comes from the month after the fire.** | nb14 calls `filterDate(date, date.advance(1,'month')).first()` on MOD13A3, whose composites are dated the 1st, so about 97% of points get the *next* month's composite. (V1 did this correctly with `fromYMD(year,month,1)`.) | Use the previous month's composite. |
| C6 ✔ | **Labels in the real-FWI validation are broken.** | nb23 snaps all **3,338,417 global** detections to the nearest of 40 points (`tree.query`, no `distance_upper_bound`, degrees as distance). That is why 24.6% of cell-days come out as "fire". XGBoost was never scored on these cell-days. | Drop the experiment. Use CEMS FWI on the full grid and score FWI and the model on the same samples. |
| C7 | **The baselines can't be compared with V3.** This is a comparability problem, not fabrication. | The nb17 "FWI Formula 1970" is a hand-weighted `T*0.5 − H*0.3 + W*0.2 − P*10` plus a sigmoid. The draft does disclose this. V1 (0.9332) was trained and tested on the *global* dataset (nb06). The repo figures `roc_comparison.png` and `roc_three_way.png` contain a hand-drawn V1 curve (`ax.plot([0,0.2,1],[0,0.85,1])`). The LR and RF numbers hard-coded in nb17 don't appear in main.pdf. | Replace the hand-weighted baseline with an LR fitted on the same 4 variables, plus CEMS FWI. Retrain V1 on the NE data. **Never use those two PNGs.** Regenerate every figure from code. |
| M1 | **Stage 1 adds no information.** | `assign_zone` is a deterministic rule. The RF that imitates it was fit on all data, including 2023, and matches the rule on 100% of points. | Remove it, or replace it with an independent taxonomy (clustering, or a published Jhum map). |
| M2 | **The SAR window includes post-fire passes.** | nb18 uses ±30 days. The effect is small (`sar_vh` AUC 0.52). | Use a [−30, −1] day window. |
| M3 | **`jhum_intensity` is not what the paper says it is.** | It counts MCD12Q1 *cropland* years over [y … y−3] and does not use FIRMS. Using the current year looks ahead. Fire rate is 0.55 at intensity 0 and 0.13 at intensity 4 (r = −0.27). `is_jhum_active` is set for only 5 points. | Use the previous year's land cover. Better still, use an independent Jhum map (C1 in the roadmap). |
| M4 | **ERA5 is same-day, and precipitation may be malformed.** | nb13 averages ERA5_LAND/HOURLY over 00–24 UTC. `total_precipitation` there is an accumulated field, so averaging it may give a wrong value. | Use `ECMWF/ERA5_LAND/DAILY_AGGR`, lagged to t−1. |
| M5 | **The evaluation design is weak.** | No early stopping or tuning. `eval_set` is the test set, which only logs metrics now but would become leakage once early stopping is added. The LOYO folds train on future years (the ±0.0003 spread is uninformative). The longitude holdout at lon > 95.93 has no buffer. | See roadmap section B. |
| M7 | **Standard checks are missing.** | There is no calibration (`CalibratedClassifierCV` is imported but unused), no CIs, no DeLong test, and no LR, RF or LightGBM on the full feature set. | See B. |
| M8 | **V2 has a wrong-signed monotone constraint.** | `days_since_last_fire` is constrained to +1, but its raw AUC is 0.15, so the data run the other way. | Fix the sign, or drop the constraints. |

The repository also has reproducibility gaps that a journal reviewer or artifact check will notice. There is no `requirements.txt` or `environment.yml`; `data/` and `*.pkl` are gitignored and the GEE assets are private; SHAP cannot be re-run in `fireenv` because `libllvmlite.dylib` is missing; and nb16's "LEAKAGE CHECK" only prints claims and wrongly states that NDVI is same-day. The deployed `app.py` takes static features from the nearest training point and falls back to defaults (`days_since_last_fire=365`, `ndvi=0.40`). It feeds live OpenWeatherMap weather into a model trained on ERA5 daily means, and converts rain with `mm/1000`.

Either describe the app as a demonstrator in the paper, or fix those inputs before calling it "real-time". (All evidence: `research_notes/NE India fire risk paper roadmap/02_code_audit.md` and `00_synthesis_plan.md`.)

## A prioritized roadmap fits in 6–10 weeks

Do the work in order of return on effort. Sections A and B are required for any venue. C adds novelty and can wait for the InGARSS or journal version. D is the rewrite. None of it needs deep learning: NE India has only about 400 cells at 0.25°, so a datacube ConvLSTM belongs in the journal version, if anywhere.

| Priority | Work item | What exactly | Effort | Needed for |
|---|---|---|---|---|
| 0 | Revoke the API key; re-run the audit checks yourself | Revoke the key. Recompute the single-feature AUCs and the month-by-class table on `data/final_dataset_v3.csv`. | 0.5 day | Everything |
| A1 | Real grid, real study area | ERA5-Land ~0.1° daily cells masked to the 8 NE states. Labels from the VIIRS 375 m FIRMS archive download. (The GEE `FIRMS` collection is MODIS MCD14DL, so state which one you use.) | 3–4 days | All |
| A2 | Event-based positives | Cluster detections into fire events and use onset day/cell as the positive. Drop persistent and static hot spots using the FIRMS `type` field. | 2 days | All |
| A3 | Two label tasks | "All vegetation fire" and "forest fire" (WorldCover tree mask, excluding Dynamic World cropland on the fire date). This doubles as a free ablation. | 1–2 days | All |
| A4 | Date-matched, buffered negatives | Negatives on the same dates as fires, with no fire within 1 cell and ±7 days. Train balanced if you want, but **test on all cell-days or a uniform sample at the real prevalence (probably <1%)**. Compare 2–3 sampling strategies. | 2–3 days | All |
| A5 | Strict ≤ t−1 features | Antecedent ERA5-Land (VPD, 7/30-day precipitation, consecutive dry days, 7-day max T), soil moisture, LST anomaly, previous-month NDVI/NDMI, SAR [−30, −1], Jhum from the previous year, history from a pre-2021 archive. | 5–7 days | All |
| A6 | Full-grid CEMS FWI baseline | Download `cems-fire-historical-v1` for NE India 2021–23. FWI, ISI, BUI, FFMC, DMC and DC become a baseline and candidate features. This replaces the 40-cell experiment. | 1–2 days | All |
| B1 | Splits | A temporal split (2021–22 → 2023) **and** spatial block CV (1–2° blocks or leave-one-state-out). Show random CV next to spatial CV. | 1–2 days | All |
| B2 | Metrics | ROC-AUC, PR-AUC at real prevalence (alongside the prevalence baseline), Brier score and reliability diagram, fire capture in the top 10% of area, block-bootstrap 95% CIs, DeLong tests. | 2–3 days | All |
| B3 | One model loop | LR, RF, XGBoost and LightGBM (plus FWI and its components) on identical folds, with early stopping on a validation fold, never on the test fold. | 1 day | All |
| B4 | Grouped ablation and attribution | Weather → +antecedent → +vegetation/SAR → +human → +fire history, plus a model with no fire history. Grouped SHAP or permutation importance, with stability across folds. | 2 days | All |
| C1 | Independent Jhum layer | Das et al. 2021 Landsat shifting-cultivation maps (ask the authors for the rasters), or the NRSC Wastelands shifting-cultivation class. Test the neighbourhood hypothesis (max within 10 km). | 2–5 days, plus wait time | InGARSS / journal |
| C2 | Forecast framing | Inputs ≤ t, target at t+1, and a lead-time curve (t+1, t+3, t+7), following Kondylatos et al. 2022. | 2 days | InGARSS / journal |
| C3 | Sequence and datacube models | LSTM on 10–30-day sequences; ConvLSTM on SeasFire/Mesogeos-style cubes. | 1–4 weeks | Journal only |
| D | Rewrite, release, references | See the writing section. Release code with a requirements file and a Zenodo dataset DOI. | 1–2 weeks | All |

The weekly totals add up as follows. A is about 2–3 weeks, B about 1–2 weeks and D about 1–2 weeks, which is where the 6–10-week figure comes from. C adds 1–3 weeks. Contact the Jhum-map authors in week 1, because their reply time, not your coding, is what limits C1. (Effort figures: `00_synthesis_plan.md` and `04_data_and_method_upgrades.md`.)

### Datasets and Earth Engine IDs

| Layer | ID / access | Notes | Effort |
|---|---|---|---|
| Fire labels (primary) | FIRMS VIIRS 375 m archive download, or `NASA/VIIRS/002/VNP14A1` | The GEE `FIRMS` collection is MODIS. VIIRS catches small Jhum and understory fires. | — |
| Burned area (sensitivity check) | `MODIS/061/MCD64A1`; `ESA/CCI/FireCCI/5_1` (ends 2020) | Misses small burns, so use it only as a check. | 1 d |
| FWI baseline | CEMS `cems-fire-historical-v1` on EWDS ([dataset](https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1)), 0.25° daily, 1940–present ([Vitolo et al. 2020](https://doi.org/10.1038/s41597-020-0554-z)) | Not in the official GEE catalog (unverified), so download NetCDF. | 1–2 d |
| FWI alternative | GFWED (MERRA-2), `projects/climate-engine-pro/assets/ce-merra2_fwi-daily` | ~0.5°×0.625°, about a 5-month lag. | 1 d |
| Weather and antecedent conditions | `ECMWF/ERA5_LAND/DAILY_AGGR` | VPD, 7/30-day precipitation, dry-day runs, lagged RH. Likely the biggest single gain. | 2–3 d |
| Soil moisture | ERA5-Land `swvl1–4`; `NASA/SMAP/SPL4SMGP/008` (v007 superseded) | | 1 d |
| Land surface temperature | `MODIS/061/MOD11A1` (daily), MOD11A2 (8-day) | Lagged anomaly; cloud gaps. | 1 d |
| NDVI / NDMI / NBR | `MODIS/061/MOD13A3` (previous month); `MODIS/061/MOD09A1` 8-day NDMI; `COPERNICUS/S2_SR_HARMONIZED`; `LANDSAT/LC09/C02/T1_L2` | Monsoon cloud: use pre-season medians for S2 and Landsat. | 2 d |
| SAR | Sentinel-1 GRD IW (as now), window [−30, −1] | | 0.5 d |
| Land cover / forest mask | `ESA/WorldCover/v200`; `GOOGLE/DYNAMICWORLD/V1`; `MODIS/061/MCD12Q1` | Forest/crop/shrub fraction per cell. | 1 d |
| India forest type | Roy/Reddy et al. 2015 vegetation type, ORNL DAAC | | 1–2 d |
| Roads | OSM via Geofabrik NE extract; GRIP4 (NE coverage unverified) | | 0.5–1 d |
| Night lights | `NOAA/VIIRS/DNB/ANNUAL_V22`; `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | | 0.5 d |
| Population and settlement | `JRC/GHSL/P2023A/GHS_POP`, `GHS_BUILT_S`, `GHS_SMOD` | | 0.5 d |
| Jhum maps | Das et al. 2021 DTMT 1975–2018; Landsat fallow maps (repository.ias.ac.in/140755); NRSC Wastelands Atlas on Bhuvan | Request rasters from the authors. NRSC download rights unverified. | 2–5 d |
| Independent validation | FSI Forest Fire Alert System, fsiforestfire.gov.in/lff | Point archive probably needs a request (unverified). | ? |
| Skip | Rao et al. LFMC asset `users/kkraoj/lfm-mapper/...` | Western USA only. Use NDMI and VH/VV as proxies. | — |

(Source for IDs: `04_data_and_method_upgrades.md`. Check each ID in the GEE catalog before use.)

## InGARSS 2027 is the realistic home; IGARSS 2027 is a stretch

InGARSS has run every year since 2023, always in December, with paper deadlines in mid-June to mid-July. The 2025 edition (IIIT Bhubaneswar, 10–13 Dec) had a 15 June 2025 deadline and published in IEEE Xplore, with a JSTARS special issue (grss-ieee.org 2025 event page, via `03_venues_and_literature.md`). The 2026 edition (Hyderabad, 1–4 Dec) closed in June–July 2026 ([InGARSS 2026 dates](https://ingarss2026.co.in/dates)). **InGARSS 2027 has not been announced**, so the ~Jun–Jul 2027 deadline is an extrapolation. The 2026 author rules are the best guide, but treat them as a proxy for 2027: up to 5 pages free, with paid 6th and 7th pages and a maximum of 6 content pages plus 1 page of references; the IEEE template, submitted through EDAS (2025 used CMT, so the system can change); at least 3 reviewers; similarity under 30% overall and under 10% from any single source; AI-generated content capped at 25% and disclosed; and **an in-person presentation required for Xplore inclusion** ([InGARSS 2026 authors](https://ingarss2026.co.in/authors)). GRSS offers about 100 student travel grants, which matters for a student author.

IGARSS 2027 is in Reykjavík, 11–16 July 2027. The portal opens 10 Nov 2026, the paper is due on **10 or 11 Jan 2027 depending on the source (plan for the 10th)**, and notification is 12 March 2027. Only a full 4-page paper goes into Xplore or qualifies for the Student Paper Competition. An abstract-only submission can be presented but is not published ([IGARSS 2027](https://www.grss-ieee.org/event/2027-ieee-international-geoscience-and-remote-sensing-symposium/)). The deadline is the hard part: A and B have to be finished by mid-December, which is the low end of the 6–10-week estimate.

The two venues also interact. **IGARSS notifies on 12 March, before the InGARSS deadline. If IGARSS accepts the paper, it goes into Xplore and cannot go to InGARSS as the same paper.** At that point the InGARSS submission needs a clearly different contribution, such as the forecast framing (C2) or the independent Jhum layer (C1), or you move straight to the journal track. If IGARSS rejects it, the reviews are free feedback for a 6-page InGARSS version. That trade-off makes the IGARSS attempt worth it if you can make the date, and fine to skip if you can't.

| Venue | Deadline | Length / format | Bar | Recommendation |
|---|---|---|---|---|
| **InGARSS 2027** (India, ~Dec 2027) | ~mid-Jun to mid-Jul 2027 (**not announced**) | ≤6 + 1 pp, IEEE template, EDAS (per 2026) | Moderate | **Primary target.** |
| IGARSS 2027, Reykjavík, 11–16 Jul 2027 | ~10 Jan 2027; portal opens 10 Nov 2026 | 4 pp for Xplore | Moderate | Optional stretch; decide by about 18 Dec. |
| IEEE JSTARS (InGARSS extension or rolling) | Rolling / special issue | Full paper; OA fee about US$1,800–2,160 | Moderate–high | Journal version with C1–C2. |
| MDPI *Remote Sensing* / *Fire* / *Forests* | Rolling, 4–8 weeks to decision | Full paper; APC (amount unverified) | Moderate | Good alternative journal. |
| *Ecological Informatics* | Rolling | Full paper | Moderate–high | Where Sarkar et al. 2024 was published. |
| IEEE GRSL | Rolling, about 30-day turnaround | 5 pp | High | Only with a sharp methodological result. |
| *Int. J. Wildland Fire* | Rolling | Full paper | High | Needs a fire-science contribution. |
| ISPRS Geospatial Week 2027, Warsaw, 19–24 Sep | Likely early 2027 (unverified) | Annals about 8 pp | Moderate | Possible alternative. |
| Climate Change AI workshops (ICLR / NeurIPS 2027) | ~Feb / ~Aug 2027 (unverified) | 4 pp, non-archival | Moderate | Visibility only; doesn't block a journal. |
| ISG–ISRS National Symposium | Usually late Nov (2026 call not found) | — | Low | Too soon and low value. |

(Venue facts: `03_venues_and_literature.md`, with sources listed there, including events.vtools.ieee.org/m/537762 and grss-ieee.org/conferences/future-igarss.)

## Missing citations: grow the list from 11 to about 30

The draft cites 11 works. That is thin for a reviewer who knows the fire-danger ML literature, and it misses the papers that would have caught C3 and C4 early. The table groups additions by the argument each one supports. A DOI marked **"from notes"** was found in web research. **"Added, verify"** means I filled it in from general knowledge, so check it on doi.org before citing.

| Category | Reference | DOI / ID | Status |
|---|---|---|---|
| India / NE India | Sharma, Gupta & Fatima (2022), *IJWF* 31(8):735–758, all-India ML susceptibility | [10.1071/WF22016](https://doi.org/10.1071/WF22016) | From notes |
| India / NE India | Das, Mahato, Joshi & Liou (2023), *Remote Sensing* 15(5):1340, eastern India | [10.3390/rs15051340](https://doi.org/10.3390/rs15051340) | From notes |
| India / NE India | Mishra et al. (2024), *Sci. Total Environ.* 926:171713, Odisha RF/SVM | [10.1016/j.scitotenv.2024.171713](https://doi.org/10.1016/j.scitotenv.2024.171713) | From notes |
| India / NE India | Barman, Poddar & Sarkar (2025), Mizoram, *Results in Engineering*, AUC 0.89 | DOI not found | **Unverified** |
| India / NE India | Barik & Baidya Roy, EGU21-14231 (FWI sensitivity in India) and EGU24-14686 (ML fire danger for India) | EGU abstracts | Check for a journal version |
| India / NE India (operational) | FSI Forest Fire Alert System / Large Forest Fire monitoring (fsiforestfire.gov.in); NESAC NER fire assessment | Web | Cite as operational context |
| Methods critique | Roberts et al. (2017), *Ecography* 40(8):913–929, CV for structured data | [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881) | Added, verify |
| Methods critique | Meyer & Pebesma (2021), *Methods Ecol. Evol.* 12:1620–1633, area of applicability | [10.1111/2041-210X.13650](https://doi.org/10.1111/2041-210X.13650) | Added, verify |
| Methods critique | Kapoor & Narayanan (2023), *Patterns* 4(9), leakage in ML-based science | [10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | Added, verify |
| Methods critique | Valavi et al. (2019), *Methods Ecol. Evol.*, blockCV | [10.1111/2041-210X.13107](https://doi.org/10.1111/2041-210X.13107) | Added, verify |
| Methods critique | Hirzel et al. (2006), *Ecol. Modelling*, continuous Boyce index | [10.1016/j.ecolmodel.2006.05.017](https://doi.org/10.1016/j.ecolmodel.2006.05.017) | Added, verify |
| DL fire-danger benchmarks | Kondylatos et al. (2022), *GRL* 49(17), next-day fire danger beats FWI | [10.1029/2022GL099368](https://doi.org/10.1029/2022GL099368) | From notes |
| DL fire-danger benchmarks | Prapas et al. (2021), daily wildfire danger with DL, NeurIPS workshop | [arXiv:2111.02736](https://arxiv.org/abs/2111.02736) | From notes |
| DL fire-danger benchmarks | Kondylatos et al. (2023), Mesogeos, NeurIPS Datasets & Benchmarks | Not given | Find the proceedings link |
| DL fire-danger benchmarks | Karasante, Alonso et al. (2025), SeasFire cube, *Scientific Data* | [10.1038/s41597-025-04546-3](https://doi.org/10.1038/s41597-025-04546-3) | From notes |
| DL fire-danger benchmarks | Prapas et al. (2023), TeleViT, ICCV workshops; Huot et al. (2022), Next Day Wildfire Spread, *IEEE TGRS* 60; Singla et al. (2021), WildfireDB, NeurIPS D&B | Not given | Optional; find DOIs |
| FWI evaluation | Vitolo, Di Giuseppe et al. (2020), *Scientific Data* 7:216, the CEMS FWI | [10.1038/s41597-020-0554-z](https://doi.org/10.1038/s41597-020-0554-z) | From notes, **must cite** if you use CEMS |
| FWI evaluation | Shmuel et al. (2025), *npj Nat. Hazards* 2:74 (already cited) | [10.1038/s44304-025-00126-y](https://doi.org/10.1038/s44304-025-00126-y) | From notes |
| FWI evaluation | Shmuel et al. (2023), ML-based fire weather indices, *MLST* | [10.1088/2632-2153/acc008](https://doi.org/10.1088/2632-2153/acc008) | From notes |
| FWI evaluation | Field (2020), *NHESS* 20:1123, GFWED evaluation | [10.5194/nhess-20-1123-2020](https://doi.org/10.5194/nhess-20-1123-2020) | Added, verify |
| SAR / fuel moisture | Rao, Williams, Flefil & Konings (2020), *RSE* 245:111797, LFMC from SAR + optical | [10.1016/j.rse.2020.111797](https://doi.org/10.1016/j.rse.2020.111797) | From notes |
| SAR / fuel moisture | Pirotti et al. (2023), *Remote Sensing* 15(3):823 (already cited) | [10.3390/rs15030823](https://doi.org/10.3390/rs15030823) | Added, verify |
| Jhum mapping | Das, Mudi, Behera, Barik, Mishra & Roy (2021), *Remote Sensing* 13(6):1066, Landsat 1975–2018 in GEE | [10.3390/rs13061066](https://doi.org/10.3390/rs13061066) | Added, verify |
| Jhum mapping | Shifting-cultivation burn area, ensemble approach (2022), *Trees, Forests and People* (Assam, Manipur, Meghalaya) | Not found | **Authors unverified** |
| Jhum mapping | Das et al. (2025), book chapter, RF burn and deforestation mapping in Manipur, Meghalaya and Nagaland | Not found | Unverified |

The Kapoor & Narayanan, Roberts and Meyer & Pebesma papers are the most important additions. Citing them shows the reviewer you know the failure modes in the current draft and designed the evaluation to avoid them. (List: `03_venues_and_literature.md`.)

## Week-by-week schedule from 26 October 2026

The plan runs both tracks. Weeks 1–8 (A and B) are needed whichever venue you choose. On **18 December**, decide go or no-go on IGARSS: submit only if B2's metrics are final and the CIs are computed. If not, put weeks 9–11 into C1/C2 and InGARSS gets a stronger paper.

| Week (Mon) | Work | Milestone / gate |
|---|---|---|
| W1, 26 Oct | Revoke the OWM key and move secrets to env vars. Re-run the audit checks. Choose the study area (8-state mask recommended). Start the VIIRS archive download. Email the Das et al. 2021 authors for Jhum rasters. Show the supervisors (Abudin, Sarkar) this plan. | Key revoked; supervisors agree |
| W2, 2 Nov | A1 grid plus state mask; A2 fire-event clustering; A3 forest mask | Label table v4 |
| W3, 9 Nov | A5 weather: ERA5-Land DAILY_AGGR antecedent variables, soil moisture, LST anomaly | IGARSS portal opens 10 Nov |
| W4, 16 Nov | A5 remainder: previous-month NDVI/NDMI, SAR [−30, −1], previous-year land cover, pre-2021 FIRMS history | Feature table v4, all ≤ t−1 |
| W5, 23 Nov | A4 date-matched, buffered negatives plus a prevalence-true test set; A6 CEMS FWI download and join | Dataset v4 frozen |
| W6, 30 Nov | B1 temporal plus spatial block CV; B3 LR/RF/XGB/LGBM/FWI loop | First honest numbers |
| W7, 7 Dec | B2 metrics: PR-AUC, Brier, reliability, top-10% capture, bootstrap CIs, DeLong | Results tables |
| W8, 14 Dec | B4 grouped ablation plus grouped SHAP; regenerate all figures from code | **18 Dec: IGARSS go/no-go** |
| W9, 21 Dec | (go) Write the 4-page IGARSS paper. (no-go) Start C2 forecast framing. | Holiday week; plan for low output |
| W10, 28 Dec | (go) Full draft to supervisors; similarity check. (no-go) C2 lead-time curve. | |
| W11, 4 Jan | (go) Revise and **submit by Fri 8 Jan** (2-day buffer). (no-go) C1 if rasters have arrived. | IGARSS deadline ~10 Jan |
| Jan–Feb 2027 | C1 independent Jhum layer and neighbourhood test; C2 if not done. Release code (`requirements.txt`) and a Zenodo dataset. | Repo public and reproducible |
| 12–15 Mar 2027 | IGARSS notification | **Gate:** accepted → InGARSS paper must lead with C1/C2 as a distinct contribution, or go to JSTARS. Rejected → fold the reviews into a 6-page InGARSS version. |
| Mar–Apr 2027 | Expand to 6 pages; add the forest vs all-fire task comparison and the random vs spatial CV analysis | InGARSS draft v1 |
| May 2027 | Supervisor review; reference check; AI-disclosure and similarity checks against the 2027 rules once posted | Watch for the InGARSS 2027 CFP |
| Jun 2027 | Final polish; **submit by mid-June** (assume the earliest historical deadline) | InGARSS submission |
| Jul 2027 + | Apply for a GRSS student travel grant; start the JSTARS/MDPI extension (C3, FSI validation, 0.1° resolution) | Journal track |

## Writing fixes: several draft claims describe things the code doesn't do

Some fixes are wording, but the important ones are claims the audit shows to be false. Fix these first, because a reviewer who checks the code or data will find them.

| Draft location | Current claim | Problem | Fix |
|---|---|---|---|
| Abstract, contributions, §I, §III, §VI-B | `jhum_intensity` is "dynamic, fire-history-informed", "built from recent fire recurrence" | M3: it counts MCD12Q1 cropland years and doesn't use FIRMS. **§VI-B's whole scale argument for the negative constraint explains a feature the code doesn't compute.** | Describe what the feature actually is, or replace it with an independent Jhum layer (C1). Rewrite or cut §VI-B. |
| Contributions, §III, §VI-D, §VII | "20,000-cell grid", "0.25° grid… yielding 20,000 cells", "0.24% reduction from the nominal grid", "full 20,000-cell grid" | C1: there is no grid; the 20,000 is a row count | Describe the real (rebuilt) grid and the cell-day counts. |
| Title, §I | "Northeast India"; "27,853 detections across the region" | C2: about 46% of fire points are in Myanmar | Mask to the 8 states, or retitle. Recount the detections after masking. |
| Table I | "NASA FIRMS" | Sensor not stated | Write "FIRMS VIIRS S-NPP 375 m (archive)" or MODIS, as appropriate. |
| Table II, abstract, §V SHAP, §VI-A | `fire_frequency_3yr` and `days_since_last_fire` listed as "Human activity"; "human-activity features outrank weather" | C4: these mostly measure persistence of fires already burning, not human activity | Move them into a separate "fire history" group, and make claims only from the grouped ablation with and without history. |
| §III split, Table V | LOYO "confirming the result is not an artifact" | M5: the folds train on future years, so the ±0.0003 spread is uninformative | Replace with forward temporal plus spatial block CV, with CIs. |
| §V "Validation against the real FWI", Table VI, Fig. 1, abstract, conclusion | 0.6477; Mann-Whitney p = 4.98×10⁻¹⁹⁵; "holds within 11 of 12 months"; "33-point gap" | C6: labels built from global detections. **These numbers must be deleted, not reworded.** | Use the full-grid CEMS FWI scored on the same samples as the model. |
| Table IV | Met baseline 0.9105, V1 0.9332 | C7: hand-weighted baseline; V1 trained on global data | Use a fitted LR on the same 4 variables, CEMS FWI, and the B3 model loop on identical folds. |
| §IV Stage 1 | RF "learns to reproduce this labeling" | M1: it is a lookup of a rule, fit on the test years | Remove Stage 1, or replace it with an independent taxonomy. That also removes the "two-stage" title claim, which is fine. |
| §IV | Fixed hyperparameters (300 trees, depth 6, lr 0.05) | No tuning reported | Tune on a validation fold (with early stopping there, never on the test set) and report it. |
| §V spatial holdout | lon > 95.93 "confirms… generalizes" | No buffer; a single block | Spatial block CV or leave-one-state-out, shown next to random CV. |
| §III, §VI-C SAR | ±30-day window | Includes post-fire passes | Use [−30, −1] and say so. |
| §V, §VII | Precision/recall at 0.5 on balanced data | Meaningless at real prevalence | Report PR-AUC, the prevalence baseline and calibration. **Low PR-AUC at <1% prevalence is normal; say so.** |
| §IV, §VI-D | "honest limitation rather than a defect to hide/conceal" | Defensive tone | State the limitation plainly. |
| §VII | PINN fire-spread paragraph | Speculative and off-scope | Delete. |
| §VII Deployment | "submission to a Tier 3 IEEE conference or MDPI Remote Sensing" | Should never appear in a manuscript | Delete. |
| Abstract, §VIII | "public, real-time queryable web application" | The app uses frozen nearest-point features and defaults | Call it a "demonstrator", or fix the app inputs first. |
| Acknowledgment | AI-use disclosure, "<25%" | Fine in principle | Recheck against the 2027 rules once posted. Keep it accurate after the rewrite. |
| Reference [2] | Sarkar et al. 2024, *Ecol. Inform.* 81:102598 | Search didn't confirm the details | Verify the authors, volume and article number on the publisher page. |

The new abstract should claim only what the rebuilt evaluation shows. Give the AUC with a CI under spatial CV, the PR-AUC next to the prevalence baseline, the same-sample comparison with CEMS FWI, and what the ablation says about the human, vegetation/SAR and fire-history groups. Don't write in a number before you have it.

## Unverified items to check before relying on them

| Item | Why it's uncertain | How to check |
|---|---|---|
| **All audit numbers** (single-feature AUCs, month table, country split) | Measured by the audit, but you should reproduce them | Re-run the single-feature AUCs and the month-by-class histogram on `data/final_dataset_v3.csv` (W1). |
| Country split (C2) | Natural Earth low-resolution borders, so the counts are approximate | Redo the join with GADM or Survey of India boundaries. |
| InGARSS 2027 dates, location, page and AI rules, submission system | Not announced; based on the 2026 rules and the 2025 pattern | Watch grss-ieee.org and the 2027 site from April 2027. |
| Whether InGARSS review is blind, and whether there is an abstract-only track | Not found | Check the 2027 CFP. |
| IGARSS 2027 deadline, 10 vs 11 Jan | Sources disagree | Plan for the 10th. |
| ISPRS GSW 2027 and CCAI 2027 deadlines | Not announced | Check in Dec–Jan. |
| MDPI APCs; JSTARS OA fee range | Fees change | Check the publisher pages. |
| CEMS FWI in the official GEE catalog | Not confirmed | Assume EWDS download. |
| GRIP4 coverage of NE India; Globe-LFMC India coverage | Not confirmed | Check the dataset pages. |
| NRSC Wastelands shifting-cultivation download rights; FSI point-level fire archive | Probably needs a request | Email NRSC/FSI through C-DAC CINE. |
| Barman 2025 DOI; Meghalaya 2003–2023 study (seen only in EastMojo news, Jun 2024); *Trees, Forests and People* 2022 authors; Suresh Babu & Pillutla year | Not located | Search Google Scholar; don't cite until found. |
| DOIs marked "Added, verify" | Filled in from general knowledge, not from the research notes | Resolve each on doi.org. |
| Sarkar et al. 2024 citation details | Not confirmed by search | Check the publisher page. |
| InGARSS 2021 city and the 2022 gap | Historical detail only | Not needed for the paper. |

## Conclusion

The rebuild can change the paper's story. If fire history and season account for most of what V3 learned, the honest result is a paper that measures, for NE India specifically, how much leakage-like design choices inflate fire-risk AUCs and how much signal is left once they are removed. A methods-aware InGARSS reviewer is more likely to accept that paper than one claiming a 0.98 AUC, and it is a sound base for a JSTARS extension. If a strong, calibrated gain over same-sample CEMS FWI survives spatial CV, you will have a credible regional result that the Sarkar 2024 and Sharma 2022 lineage of susceptibility maps does not offer. Either way the result is publishable, and the deciding factor is whether you start the rebuild in the next two weeks.

Whichever way it goes, the reusable assets are the code, the event-based labelling and an open Zenodo dataset for a region with no public benchmark. Releasing them properly turns an internship project into something other researchers can cite. Revoke the key first, though.
