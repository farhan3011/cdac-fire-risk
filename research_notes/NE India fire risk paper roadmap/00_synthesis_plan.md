# Plan: Improvement roadmap for the NE India fire-risk paper (target: InGARSS 2027)

## Context
You asked how much the C-DAC CINE internship paper (main.pdf, 6-page IEEE draft) can be improved, how
feasible that is, and where to submit it. I compared three things: the draft, the actual notebooks and
data (a read-only audit), and recent literature and venue rules (web research). After you approve, I will
write this up as `reports/NE India fire risk paper roadmap.md`. I won't change any code, data or the paper.

## Verdict
The topic, the region, the GEE pipeline and the deployed app are a solid base. The headline numbers
(AUC 0.9777, the "+33 pt over FWI" gap) will **not** survive peer review, because the audit found
design flaws that inflate them. The paper can be published once they are fixed, which is roughly
6–10 weeks of focused work. InGARSS 2027 (deadline expected around Jun–Jul 2027, ≤6+1 pages) is a
realistic, comfortable target. IGARSS 2027 (Reykjavík, 4-page paper due about 10 Jan 2027) is possible
only if you start now. The best follow-on is an extended JSTARS version (InGARSS papers are invited to
extend there) or MDPI Remote Sensing / Fire.

## Critical issues found in the code (fix before submitting anywhere)
| # | Issue | Evidence | Fix |
|---|---|---|---|
| C1 | There is no "0.25° grid of 20,000 cells" | nb07: 10k random FIRMS points + 10k uniform random land points; the 20k is a row count | Describe it honestly as a point sample, or rebuild on a real grid (see A1) |
| C2 | Only about 42% of samples are in India; 46% of fire points are in Myanmar | Point-in-country join against the bounding box | Either mask to the 8 NE states (cleaner, matches the current title) or retitle the study area as "NE India and adjoining Indo-Burma region" |
| C3 | Negatives use random dates, so season alone separates the classes | 87% of fires fall in Mar–Apr, while negatives are spread evenly across months; humidity alone scores AUC 0.916 | Draw negatives on the same dates as fires, with spatial/temporal buffers, and test at realistic prevalence |
| C4 | The fire-history features mostly detect fires already burning | nb12 already uses strictly earlier days (`d < current_date`), so this is not same-day leakage. But positives are taken from multi-day fire clusters: 14.9% of fires had a detection ≤1 day earlier in the same bin, and `days_since_last_fire` + `fire_frequency_3yr` alone give AUC 0.917. History starts 2021-01-01, so the "3-year" window is truncated | Collapse detections into fire events and use event-onset dates as positives (or blank history from the last k days / the same event); use a pre-2021 FIRMS archive; report results with and without history |
| C5 | NDVI comes from the month *after* the fire | nb14 `filterDate(date, date+1month)` on a product dated the 1st of each month | Use the previous month's composite |
| C6 | Labels in the real-FWI validation are broken | nb23 snaps all 3.3M **global** detections to the nearest of 40 points with no distance cap (24.6% base rate) | Use CEMS FWI on the full grid; score FWI and the model on the same samples |
| C7 | The baselines can't be compared with V3 | The meteorological baseline (nb17) is a hand-weighted formula, not fitted (the paper does disclose this). V1 (0.9332) was trained and tested on the *global* dataset (nb06), so it doesn't belong in the same table as V2/V3. The repo's `roc_comparison.png` / `roc_three_way.png` contain a hand-drawn V1 curve, so never use them in the paper | Replace the hand-weighted baseline with an LR on the same 4 variables plus CEMS FWI; retrain V1 on the NE dataset; regenerate figures from code |
| M1 | Stage 1 adds nothing | RF reproduces a deterministic rule 100% of the time and was fit on the test years too | Remove it, or replace it with an independent taxonomy (clustering or a published Jhum map) |
| M2–M4 | SAR window includes post-fire passes; Jhum index (MCD12Q1) uses the current-year product; ERA5 is same-day, and the precipitation aggregation may be wrong | nb18, nb19, nb13 | SAR [-30,-1] days; Jhum from the previous year; ERA5 lagged to t-1 |
| M5–M8 | Leave-one-year-out trains on future years; no CIs, DeLong test, calibration or PR-AUC; wrong monotone direction in V2 | nb21, nb22 | See B |
| ⚠ | **An OpenWeatherMap API key is in the public git history** (commit df4bd9f) | `scripts/config.py` | Revoke and replace the key today |

## Improvement roadmap (ordered by return on effort)
**A. Rebuild the dataset honestly (about 2–3 weeks)**
1. Put the samples on a real grid in the 8 NE states: ERA5-Land at ~0.1° daily is a natural choice. Labels are FIRMS VIIRS (archive download, not the MODIS-only `FIRMS` collection in GEE), with a forest/land-cover mask (WorldCover) so you have two tasks: "all vegetation fire" and "forest fire".
2. Draw negatives on the same dates as fires, with buffers. Train balanced if you like, but **evaluate at the real prevalence** (cell-days).
3. Use a strict time cutoff: every feature uses data from ≤ t-1. Antecedent weather from `ECMWF/ERA5_LAND/DAILY_AGGR` (VPD, 7- and 30-day precipitation, consecutive dry days), soil moisture, MODIS LST anomaly, previous-month NDVI/NDMI, pre-date SAR.
4. A full-grid FWI baseline from the CEMS `cems-fire-historical-v1` dataset (0.25°, daily, free via EWDS; Vitolo et al. 2020). It takes 1–2 days and replaces the 40-cell experiment.

**B. Evaluation that holds up in review (about 1–2 weeks)**
- Temporal split (2021–22 → 2023) **and** spatial block CV (1–2° blocks or leave-one-state-out). Show random vs spatial CV side by side.
- Metrics: ROC-AUC, PR-AUC at real prevalence, Brier score and a reliability diagram, top-10%-area fire capture; 95% bootstrap CIs over spatial blocks; DeLong tests.
- Models in one loop: LR, RF, XGBoost, LightGBM, plus FWI and its components.
- Grouped ablation: weather → +antecedent → +vegetation/SAR → +human → +fire history, plus a "no fire history" model. Grouped SHAP / permutation importance, with stability across folds.

**C. Strengthen the novelty (optional, about 1–3 weeks)**
- An independent Jhum layer (Das et al. 2021 Landsat shifting-cultivation maps, or the NRSC wasteland class) in place of the circular index, then test the neighbourhood-Jhum hypothesis (max within 10 km).
- Forecast framing: predict fire at t+1 from data up to t, with a lead-time curve (Kondylatos et al. 2022).
- Deep learning (ConvLSTM etc.) is **not** needed for InGARSS; keep it for the journal version.

**D. Writing fixes**
- Rewrite the claims to match the new results. The honest AUC is unknown until the rebuild, so don't anchor on 0.97. Frame the contribution as three things: the same-sample gain over FWI, the grouped ablation, and how much random CV inflates results compared with spatial CV. PR-AUC at real prevalence (<1%) will look low; that is normal, so report it next to the prevalence baseline.
- Remove the "Tier 3 IEEE conference / MDPI" sentence, the PINN speculation, and "honest limitation rather than a defect" phrasing.
- Grow the references from 11 to about 30: Roberts 2017, Meyer & Pebesma 2021, Kapoor & Narayanan 2023, Vitolo 2020, Kondylatos 2022/2023, Prapas 2021, SeasFire 2025, Rao 2020, Sharma 2022 (IJWF), Das 2023, Das 2021 (Jhum), Barman 2025 (Mizoram), FSI fire alert system.
- Check that the AI-disclosure wording meets InGARSS rules (≤25% AI content, disclosed), plus the similarity limits (<30% overall, <10% from any one source).
- Release the code with a requirements file; make the GEE assets public or export the dataset to Zenodo.

## Venue timeline
| Venue | Deadline | Length | Recommendation |
|---|---|---|---|
| IGARSS 2027, Reykjavík, Jul 2027 | ~10 Jan 2027 | 4 pp | Stretch: needs A+B done by December |
| **InGARSS 2027 (India, ~Dec 2027)** | ~Jun–Jul 2027 (not yet announced) | ≤6+1 pp, EDAS | **Primary target** |
| IEEE JSTARS (InGARSS extension) / MDPI Remote Sensing or Fire / Ecological Informatics | rolling | full paper | Journal version with C |
| Climate Change AI workshops (ICLR/NeurIPS 2027) | ~Feb / ~Aug 2027 | 4 pp, non-archival | Optional, adds visibility without blocking journal publication |

## Report deliverable (after approval)
- Save the three research outputs (code audit, venues and literature, data and methods) to `research_notes/NE India fire risk paper roadmap/`. Then a report-writer agent synthesizes them into the report, as the deep-research process specifies.
- Create the folder `reports/`, then write `reports/NE India fire risk paper roadmap.md` with the sections above, expanded: an evidence table with notebook references, a dataset/GEE ID table, a categorized citation list with DOIs, a week-by-week schedule, and a list of unverified items (InGARSS 2027 dates, NRSC/FSI data access, some DOIs).
- No changes to the code, data or paper.

## Spot-checked by me (re-run read-only)
- nb07 L19–23: negatives come from `np.random.uniform(21.5,29.5)` / `(89.5,97.5)` with `np.random.choice(date_range)` dates ✔
- nb14 L21: `.filterDate(date, date.advance(1,'month'))` ✔
- nb23: `tree.query(firms[['lat','lon']])` over `firms_clean.csv` (the global data), with no distance cap ✔
- Month by class, final_dataset_v3: fires in Mar 5,339 / Apr 3,298, Jun–Oct 0–10; non-fires 698–889 every month ✔

## Verification
- Every numeric claim in the report traces to either an audit finding (notebook plus measured value) or a cited URL.
- Unverified items are flagged explicitly.
- Before you rely on any audit number, re-run it quickly yourself: single-feature AUCs on `data/final_dataset_v3.csv`, and the month histogram by class.
