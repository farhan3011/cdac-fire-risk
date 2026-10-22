# CONTEXT (resume here)

**Current Task:** v4 rebuild of the fire-risk pipeline to fix the audit issues. Roadmap: `reports/NE India fire risk paper roadmap.md`. Primary target: InGARSS 2027.

**Key Decisions:**
- Grid is 0.1° ERA5-Land over the 8 NE states (2,364 cells). FIRMS VIIRS S-NPP 2020–23 comes from the API (`~/.firms_map_key`), filtered to `type==0`.
- Positives are onsets: no fire in the same cell in the previous 7 days. Negatives are drawn from the same at-risk pool, with no wider buffer, because a buffer leaks through the fire-history features. Training uses date-matched negatives; the 2023 test set is weighted to true prevalence.
- Scores are prior-corrected with a per-month prior from 2021–22. The main model is chosen by spatial CV on 2021–22 (currently XGBoost). All features use data up to t-1.

**Results (results/v4, 2023 test, prevalence 0.71%, 56 features, tuned XGBoost):** ROC-AUC 0.916 (CI 0.906–0.924), PR-AUC 0.101, 70% of fires in the top 10% of area. CEMS FWI scores 0.809. Removing the fire-context group lowers PR-AUC from 0.100 to 0.093. Forest-edge and anomaly groups add about 0.

**Next Steps:**
- Commit the scripts and notebooks. Then: CIs on the ablation differences, grouped SHAP, the forest-masked task.
- Extend to 2013–2023 (FIRMS API, ERA5, monthly layers) for testing on multiple years.
- Rewrite the paper around v4.
