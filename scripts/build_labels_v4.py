"""V4 labels: real 0.1° grid over the 8 NE states, event-onset positives,
date-matched buffered negatives (train) and a prevalence-true weighted test set.

Fixes audit issues C1 (no real grid), C2 (points outside India),
C3 (random-date negatives) and C4 (positives inside ongoing fire clusters).

Run from repo root:  python scripts/build_labels_v4.py
Outputs (data/v4/): grid_cells.csv, fire_celldays.csv, samples.csv
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

OUT = Path("data/v4")
FIRMS = OUT / "firms_viirs_ne.csv"  # VIIRS S-NPP 375 m standard processing, from fetch_firms_v4.py

STATES = ["Arunāchal Pradesh", "Assam", "Manipur", "Meghālaya",
          "Mizoram", "Nāgāland", "Sikkim", "Tripura"]
RES = 0.1                    # matches the ERA5-Land grid, cell centres on multiples of 0.1°
HISTORY_START = pd.Timestamp("2020-01-01")  # detections kept from here (fire history, onset gaps)
START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")  # sample dates
CONFIDENCE = {"n", "h"}      # VIIRS nominal + high; drop low
PERSISTENT_SHARE = 0.2       # without a FIRMS "type" column: drop cell-years burning on >20% of days (gas flares)
ONSET_GAP_DAYS = 7           # a fire cell-day is an onset if the cell had no fire in the previous N days
NEG_PER_POS = 1              # train negatives per positive, drawn on the same date
TEST_YEAR = 2023
TEST_NEG_RATE = 0.05         # fraction of 2023 non-fire cell-days kept; weight = 1/rate
SEED = 42


def build_grid():
    states = gpd.read_file(OUT / "india_adm1.geojson")
    states = states[states.shapeName.isin(STATES)][["shapeName", "geometry"]]
    assert len(states) == len(STATES), "state names changed in the boundary file"
    minx, miny, maxx, maxy = states.total_bounds
    i = np.arange(np.floor(miny / RES), np.ceil(maxy / RES) + 1).astype(int)
    j = np.arange(np.floor(minx / RES), np.ceil(maxx / RES) + 1).astype(int)
    ii, jj = [a.ravel() for a in np.meshgrid(i, j, indexing="ij")]
    pts = gpd.GeoDataFrame({"i": ii, "j": jj},
                           geometry=gpd.points_from_xy(jj * RES, ii * RES), crs=states.crs)
    # ponytail: cell kept if its centre is inside a state; partial border cells are dropped
    grid = gpd.sjoin(pts, states, predicate="within").drop(columns=["geometry", "index_right"])
    grid = grid.rename(columns={"shapeName": "state"}).reset_index(drop=True)
    grid["cell_id"] = np.arange(len(grid))
    grid["lat"], grid["lon"] = (grid.i * RES).round(2), (grid.j * RES).round(2)
    return grid[["cell_id", "i", "j", "lat", "lon", "state"]]


def load_fire_celldays(grid):
    c = pd.read_csv(FIRMS, parse_dates=["acq_date"])
    c = c[c.confidence.isin(CONFIDENCE) & c.acq_date.between(HISTORY_START, END)]
    if "type" in c:
        c = c[c.type == 0]  # vegetation fires only
    det = pd.DataFrame({"i": np.rint(c.latitude / RES).astype(int),
                        "j": np.rint(c.longitude / RES).astype(int), "date": c.acq_date})
    det = det.merge(grid[["cell_id", "i", "j"]], on=["i", "j"])
    cd = det.groupby(["cell_id", "date"]).size().rename("n_detections").reset_index()
    if "type" not in c:
        # ponytail: share-of-days heuristic for static sources; use the archive "type" field if available
        share = cd.groupby(["cell_id", cd.date.dt.year]).date.transform("size") / 365
        cd = cd[share <= PERSISTENT_SHARE]
    cd = cd.sort_values(["cell_id", "date"])
    gap = cd.groupby("cell_id").date.diff().dt.days
    # first fire of a cell counts as onset only once the gap window is fully observed
    first_ok = cd.date >= HISTORY_START + pd.Timedelta(days=ONSET_GAP_DAYS)
    cd["is_onset"] = (gap > ONSET_GAP_DAYS) | (gap.isna() & first_ok)
    return cd.reset_index(drop=True)


def neighbours(grid):
    """cell_id -> array of cell_ids in its 3x3 neighbourhood (incl. itself)."""
    idx = {(i, j): c for c, i, j in grid[["cell_id", "i", "j"]].itertuples(index=False)}
    return [np.array([idx[(i + di, j + dj)] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                      if (i + di, j + dj) in idx])
            for i, j in grid[["i", "j"]].itertuples(index=False)]


def build_samples(grid, cd):
    rng = np.random.default_rng(SEED)
    # day indices count from HISTORY_START so 2020 fires can block early-2021 negatives
    n_cells, n_days = len(grid), (END - HISTORY_START).days + 1
    day = (cd.date - HISTORY_START).dt.days.to_numpy()
    cell = cd.cell_id.to_numpy()
    key = lambda c, d: c.astype(np.int64) * n_days + d  # noqa: E731

    # At-risk cell-days: a fire can only START in a cell with no fire in the previous ONSET_GAP_DAYS,
    # so every fire day and the ONSET_GAP_DAYS after it are excluded from the negative pool. Negatives
    # and positives then share one population; any wider buffer (or none) makes the fire-history
    # features separate the classes by construction.
    d2 = day[:, None] + np.arange(ONSET_GAP_DAYS + 1)
    blocked = np.unique(key(np.repeat(cell, ONSET_GAP_DAYS + 1), d2.ravel())[d2.ravel() < n_days])

    pos = cd[cd.is_onset & (cd.date >= START)][["cell_id", "date"]].assign(fire=1, weight=1.0)
    is_test = pos.date.dt.year == TEST_YEAR

    # train: same-date negatives from the at-risk pool
    neg = []
    for d, n in pos[~is_test].groupby("date").size().items():
        di = (d - HISTORY_START).days
        cand = np.arange(n_cells)
        cand = cand[~np.isin(key(cand, np.full(n_cells, di)), blocked)]
        pick = rng.choice(cand, size=min(len(cand), n * NEG_PER_POS), replace=False)
        neg.append(pd.DataFrame({"cell_id": pick, "date": d}))
    train = pd.concat([pos[~is_test], pd.concat(neg).assign(fire=0, weight=1.0)])
    train["split"] = "train"

    # test: every 2023 onset + a uniform sample of 2023 at-risk cell-days, weighted to true prevalence
    t0 = (pd.Timestamp(f"{TEST_YEAR}-01-01") - HISTORY_START).days
    all_keys = (np.arange(n_cells, dtype=np.int64)[:, None] * n_days + np.arange(t0, n_days)).ravel()
    at_risk = all_keys[~np.isin(all_keys, blocked)]
    keep = at_risk[rng.random(len(at_risk)) < TEST_NEG_RATE]
    test_neg = pd.DataFrame({"cell_id": keep // n_days,
                             "date": HISTORY_START + pd.to_timedelta(keep % n_days, unit="D"),
                             "fire": 0, "weight": 1 / TEST_NEG_RATE})
    test = pd.concat([pos[is_test], test_neg])
    test["split"] = "test"

    s = pd.concat([train, test]).merge(grid[["cell_id", "lat", "lon", "state"]], on="cell_id")
    s = s.sort_values(["split", "date", "cell_id"]).reset_index(drop=True)
    return s, blocked, n_days


def at_risk_by_month(cd, blocked, n_cells, n_days):
    """Onsets and at-risk cell-days per (year, month), the denominator for true priors."""
    s0 = (START - HISTORY_START).days
    keys = (np.arange(n_cells, dtype=np.int64)[:, None] * n_days + np.arange(s0, n_days)).ravel()
    free = keys[~np.isin(keys, blocked)]
    dates = HISTORY_START + pd.to_timedelta(free % n_days, unit="D")
    risk = pd.Series(1, index=pd.MultiIndex.from_arrays([dates.year, dates.month])).groupby(level=[0, 1]).sum()
    on = cd[cd.is_onset & (cd.date >= START)]
    on = on.groupby([on.date.dt.year, on.date.dt.month]).size()
    t = pd.DataFrame({"no_fire_at_risk": risk, "onsets": on}).fillna(0).astype(int)
    t.index.names = ["year", "month"]
    t["at_risk"] = t.no_fire_at_risk + t.onsets
    return t.reset_index()


def check(grid, cd, s, blocked, n_days):
    assert grid.state.nunique() == len(STATES)
    onset = cd[cd.is_onset]
    prev = cd.groupby("cell_id").date.shift()
    assert ((onset.date - prev[onset.index]).dt.days.fillna(np.inf) > ONSET_GAP_DAYS).all()
    tr = s[(s.split == "train") & (s.fire == 0)]
    k = tr.cell_id.to_numpy(np.int64) * n_days + (tr.date - HISTORY_START).dt.days.to_numpy()
    assert not np.isin(k, blocked).any(), "train negative not in the at-risk pool"
    trp = s[(s.split == "train") & (s.fire == 1)]
    assert (trp.groupby("date").size().sort_index()
            == tr.groupby("date").size().reindex(trp.date.unique()).sort_index()).all(), \
        "negatives not date-matched"
    assert s.loc[s.split == "test", "date"].dt.year.eq(TEST_YEAR).all()
    assert s.loc[s.split == "train", "date"].dt.year.lt(TEST_YEAR).all()
    assert s.date.ge(START).all()


if __name__ == "__main__":
    assert FIRMS.exists(), "run scripts/fetch_firms_v4.py first"
    grid = build_grid()
    cd = load_fire_celldays(grid)
    s, blocked, n_days = build_samples(grid, cd)
    check(grid, cd, s, blocked, n_days)
    risk = at_risk_by_month(cd, blocked, len(grid), n_days)
    risk.to_csv(OUT / "at_risk_by_month.csv", index=False)

    grid.to_csv(OUT / "grid_cells.csv", index=False)
    cd.to_csv(OUT / "fire_celldays.csv", index=False)
    s.to_csv(OUT / "samples.csv", index=False)

    t = s[s.split == "test"]
    print(f"cells {len(grid)} | fire cell-days {len(cd)} | onsets {cd.is_onset.sum()} "
          f"({cd.is_onset.mean():.1%} of fire cell-days)")
    print(s.groupby(["split", "fire"]).size().to_string())
    print(f"test prevalence (weighted) {np.average(t.fire, weights=t.weight):.4%}")
    print("train positives by month:",
          s[(s.split == 'train') & (s.fire == 1)].date.dt.month.value_counts().sort_index().to_dict())
