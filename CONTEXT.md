# CONTEXT (resume here)

**Current Task:** v4 rebuild of the fire-risk pipeline to fix the audit issues. Roadmap: `reports/NE India fire risk paper roadmap.md`. Primary target: InGARSS 2027.

**Key Decisions:**
- Grid is 0.1° ERA5-Land over the 8 NE states (2,364 cells). FIRMS VIIRS S-NPP 2020–23 comes from the API (`~/.firms_map_key`), filtered to `type==0`.
- Positives are onsets: no fire in the same cell in the previous 7 days. Negatives are drawn from the same at-risk pool, with no wider buffer, because a buffer leaks through the fire-history features. Training uses date-matched negatives; the 2023 test set is weighted to true prevalence.
- Scores are prior-corrected with a per-month prior from 2021–22. Random forest is the main model. All features use data up to t-1.

**Next Steps:**
- Finish the at-risk + monthly-prior rerun, then compare against `results/v4_buffered_negatives`.
- Set up EWDS and run `download_cems_fwi_v4.py` for the FWI baseline. Tune the models on spatial folds.
- Revoke the OpenWeatherMap key. Commit the v4 scripts once the user agrees.
