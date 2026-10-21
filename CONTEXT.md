# CONTEXT (resume here)

**Current Task:** v4 rebuild of the fire-risk pipeline to fix the audit issues. Roadmap: `reports/NE India fire risk paper roadmap.md`. Primary target: InGARSS 2027.

**Key Decisions:**
- Grid is 0.1° ERA5-Land over the 8 NE states (2,364 cells). FIRMS VIIRS S-NPP 2020–23 comes from the API (`~/.firms_map_key`), filtered to `type==0`.
- Positives are onsets: no fire in the same cell in the previous 7 days. Negatives are drawn from the same at-risk pool, with no wider buffer, because a buffer leaks through the fire-history features. Training uses date-matched negatives; the 2023 test set is weighted to true prevalence.
- Scores are prior-corrected with a per-month prior from 2021–22. The main model is chosen by spatial CV on 2021–22 (currently XGBoost). All features use data up to t-1.

**Results (results/v4, 2023 test, prevalence 0.71%):** XGBoost (selected by spatial CV) has ROC-AUC 0.914 and PR-AUC 0.093, with 71% of fires in the top 10% of area. CEMS FWI scores 0.809, monthly climatology 0.797, so XGBoost beats FWI by +0.105 AUC (CI 0.084–0.131).

**Next Steps:**
- Tune the models on spatial folds; produce a grouped SHAP figure; compare all fires with forest-masked fires.
- Rewrite the paper around v4: the FWI gap, the ablation, and the v3 to v4 inflation story.
- The v4 scripts are committed as 05759ab and pushed. The OpenWeatherMap key has been rotated.
