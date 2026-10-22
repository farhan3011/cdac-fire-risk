# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Project: forest fire risk, Northeast India

ML fire-risk model for the 8 NE Indian states (C-DAC CINE internship), being prepared as a paper for IEEE InGARSS 2027. `README.md` describes the **old v3 model** (two-stage RF→XGBoost, ROC-AUC 0.978). A methodological audit showed that number was inflated. The details are in `reports/NE India fire risk paper roadmap.md` and `research_notes/`. **v4 is the current pipeline**, and the resume state is in `CONTEXT.md`.

## Environment

- Use the conda env python directly: `~/miniforge3/envs/fireenv/bin/python` (Python 3.10, xgboost pinned to 1.7.6; see `requirements.txt`).
- Run everything **from the repo root**. Scripts use paths relative to it. Notebooks `chdir('..')` themselves.
- Earth Engine project `fire-risk-analysis-497821`, which is already authenticated on this machine.
- Credentials live outside the repo: `~/.firms_map_key` (NASA FIRMS API) and `~/.cdsapirc` (Copernicus EWDS). `scripts/config.py` (OpenWeatherMap key, used by the app) is git-ignored.
- `data/` sits in iCloud-synced Documents. Large old files (`fire_archive_*.csv`, `firms_clean.csv`, `ne_india.osm.pbf`) are often **dataless placeholders**, and reading one blocks indefinitely. Check with `ls -lO` (look for `dataless`) before opening. v4 doesn't need them.

## v4 pipeline (scripts/*_v4.py → data/v4/ → results/v4/)

Run in order. Each step is idempotent and has a documenting notebook (24–29) that skips the script when its outputs exist (`RERUN = True` to force):

| Step | Script | Notebook |
|---|---|---|
| Fire detections (FIRMS API, VIIRS S-NPP 2020–23) | `fetch_firms_v4.py` | 24 |
| Grid, labels, samples | `build_labels_v4.py` | 24 |
| ERA5-Land daily per cell | `export_era5_v4.py` | 25 |
| Static, yearly and monthly cell features (GEE) | `export_cell_features_v4.py` | 26 |
| OSM railway/river/road/tea distances + WDPA protected-area / reserve-forest edges | `infra_distance_v4.py` | 26 |
| Cross-border and upwind fire context (needs FIRMS + ERA5 wind) | `fire_context_v4.py` | 26 |
| CEMS FWI baseline (GRIB via cdsapi) | `download_cems_fwi_v4.py` | 27 |
| Feature join | `build_features_v4.py` | 28 |
| XGBoost random search on spatial folds → `results/v4/best_params_xgboost.json` | `tune_v4.py` | 29 |
| Training and evaluation (reads the tuned params if present) | `train_eval_v4.py` | 29 |

Regenerate a notebook's inline outputs with `~/miniforge3/envs/fireenv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/29_v4_train_eval.ipynb`. There is no test suite. The correctness checks are `assert`s inside the scripts (`check()` in `build_labels_v4.py` and the leakage assertion in `build_features_v4.py`), and they run on every execution.

## Design invariants (breaking these silently re-inflates results)

- **Grid**: 0.1° cells centred on multiples of 0.1°, aligned with ERA5-Land pixels. `build_grid()` in `build_labels_v4.py` is the single source of truth and is imported by the export scripts. `cell_id` is deterministic.
- **Positives** are fire *onsets*: a cell-day with a detection and no detection in that cell for the previous `ONSET_GAP_DAYS` (7).
- **Negatives** come only from the same *at-risk* pool: not a fire day and not within 7 days after one in that cell. Do **not** add a spatial or temporal buffer around fires. A buffer makes the fire-history features separate the classes by construction. `build_features_v4.py` asserts `fires_cell_7d == 0` for every row.
- **Training** (2021–22) uses one date-matched negative per positive, so the model can't learn seasonality. **Test** (2023) is all onsets plus a 5% uniform sample of at-risk cell-days with `weight = 20`, i.e. true prevalence of about 0.7%. Every test metric must pass `sample_weight`.
- Scores are converted to probabilities with a **per-month prior correction** (`monthly_prior` from `data/v4/at_risk_by_month.csv`, training years only). That corrected probability is what gets evaluated, so it is comparable to FWI and to monthly climatology.
- **No feature may use information from day t or later**: weather is lagged to t-1, monthly composites come from the previous month, yearly layers from the previous year, and fire history is strictly before t.
- `MAIN_MODEL` is selected by spatial-block CV (1° blocks) on the training years, never on 2023. Ablation, importance and bootstrap differences use it.
- `FEATURE_GROUPS` in `build_features_v4.py` defines the feature set and the ablation groups. `train_eval_v4.py` imports it.

## Legacy

Notebooks 01–23, `scripts/app.py` (Streamlit app, v3 model), `models/` and `data/final_dataset_v3.csv` are the old pipeline. Keep them for reference. Their numbers and the PNGs `models/roc_comparison.png` / `roc_three_way.png` (hand-drawn V1 curve) must not be used in the paper. `CDAC_Handoff.md` describes v1/v2.

## Conventions

- Commits and files carry no Claude/AI attribution. The user commits under their own name, often running the git commands themselves.

<!-- dgc-policy-v11 -->
# Dual-Graph Context Policy

This project uses a local dual-graph MCP server for efficient context retrieval.

## MANDATORY: Always follow this order

1. **Call `graph_continue` first** — before any file exploration, grep, or code reading.

2. **If `graph_continue` returns `needs_project=true`**: call `graph_scan` with the
   current project directory (`pwd`). Do NOT ask the user.

3. **If `graph_continue` returns `skip=true`**: project has fewer than 5 files.
   Do NOT do broad or recursive exploration. Read only specific files if their names
   are mentioned, or ask the user what to work on.

4. **Read `recommended_files`** using `graph_read` — **one call per file**.
   - `graph_read` accepts a single `file` parameter (string). Call it separately for each
     recommended file. Do NOT pass an array or batch multiple files into one call.
   - `recommended_files` may contain `file::symbol` entries (e.g. `src/auth.ts::handleLogin`).
     Pass them verbatim to `graph_read(file: "src/auth.ts::handleLogin")` — it reads only
     that symbol's lines, not the full file.
   - Example: if `recommended_files` is `["src/auth.ts::handleLogin", "src/db.ts"]`,
     call `graph_read(file: "src/auth.ts::handleLogin")` and `graph_read(file: "src/db.ts")`
     as two separate calls (they can be parallel).

5. **Check `confidence` and obey the caps strictly:**
   - `confidence=high` -> Stop. Do NOT grep or explore further.
   - `confidence=medium` -> If recommended files are insufficient, call `fallback_rg`
     at most `max_supplementary_greps` time(s) with specific terms, then `graph_read`
     at most `max_supplementary_files` additional file(s). Then stop.
   - `confidence=low` -> Call `fallback_rg` at most `max_supplementary_greps` time(s),
     then `graph_read` at most `max_supplementary_files` file(s). Then stop.

## Token Usage

A `token-counter` MCP is available for tracking live token usage.

- To check how many tokens a large file or text will cost **before** reading it:
  `count_tokens({text: "<content>"})`
- To log actual usage after a task completes (if the user asks):
  `log_usage({input_tokens: <est>, output_tokens: <est>, description: "<task>"})`
- To show the user their running session cost:
  `get_session_stats()`

Live dashboard URL is printed at startup next to "Token usage".

## Rules

- Do NOT use `rg`, `grep`, or bash file exploration before calling `graph_continue`.
- Do NOT do broad/recursive exploration at any confidence level.
- `max_supplementary_greps` and `max_supplementary_files` are hard caps - never exceed them.
- Do NOT dump full chat history.
- Do NOT call `graph_retrieve` more than once per turn.
- After edits, call `graph_register_edit` with the changed files. Use `file::symbol` notation (e.g. `src/auth.ts::handleLogin`) when the edit targets a specific function, class, or hook.

## Context Store

Whenever you make a decision, identify a task, note a next step, fact, or blocker during a conversation, call `graph_add_memory`.

**To add an entry:**
```
graph_add_memory(type="decision|task|next|fact|blocker", content="one sentence max 15 words", tags=["topic"], files=["relevant/file.ts"])
```

**Do NOT write context-store.json directly** — always use `graph_add_memory`. It applies pruning and keeps the store healthy.

**Rules:**
- Only log things worth remembering across sessions (not every minor detail)
- `content` must be under 15 words
- `files` lists the files this decision/task relates to (can be empty)
- Log immediately when the item arises — not at session end

## Session End

When the user signals they are done (e.g. "bye", "done", "wrap up", "end session"), proactively update `CONTEXT.md` in the project root with:
- **Current Task**: one sentence on what was being worked on
- **Key Decisions**: bullet list, max 3 items
- **Next Steps**: bullet list, max 3 items

Keep `CONTEXT.md` under 20 lines total. Do NOT summarize the full conversation — only what's needed to resume next session.
