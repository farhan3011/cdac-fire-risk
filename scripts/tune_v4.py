"""Random search of XGBoost hyper-parameters on spatial-block folds of the TRAINING years only.
Writes results/v4/best_params_xgboost.json, which train_eval_v4.py picks up automatically.

Run from repo root:  python scripts/tune_v4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from build_labels_v4 import OUT, SEED  # noqa: E402
from train_eval_v4 import ALL, BLOCK_DEG, RES_DIR  # noqa: E402

N_TRIALS = 40
SPACE = {
    "n_estimators": [200, 400, 800, 1200],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "min_child_weight": [1, 5, 10, 20],
    "reg_lambda": [1, 5, 10],
}

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(OUT / "features_v4.csv", parse_dates=["date"])
    tr = df[df.split == "train"].reset_index(drop=True)
    block = np.floor(tr.lat / BLOCK_DEG).astype(int).astype(str) + "_" + np.floor(tr.lon / BLOCK_DEG).astype(int).astype(str)
    folds = list(GroupKFold(5).split(tr[ALL], tr.fire, block))

    def cv_auc(params):
        return np.mean([roc_auc_score(tr.fire[va], XGBClassifier(**params, random_state=SEED, n_jobs=-1)
                                      .fit(tr[ALL].iloc[ti], tr.fire[ti]).predict_proba(tr[ALL].iloc[va])[:, 1])
                        for ti, va in folds])

    default = {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}
    rows = [{**default, "spatial_cv_auc": cv_auc(default), "trial": "default"}]
    for t in range(N_TRIALS):
        p = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        p = {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
        rows.append({**p, "spatial_cv_auc": cv_auc(p), "trial": t})
        print(t, round(rows[-1]["spatial_cv_auc"], 4), p, flush=True)
    res = pd.DataFrame(rows).sort_values("spatial_cv_auc", ascending=False)
    res.to_csv(RES_DIR / "tuning_xgboost.csv", index=False)
    best = res.iloc[0].drop(["spatial_cv_auc", "trial"]).dropna().to_dict()
    best = {k: (int(v) if float(v).is_integer() and k != "learning_rate" else float(v)) for k, v in best.items()}
    json.dump(best, open(RES_DIR / "best_params_xgboost.json", "w"), indent=2)
    print("default", round(rows[0]["spatial_cv_auc"], 4), "| best", round(res.iloc[0].spatial_cv_auc, 4), best)
