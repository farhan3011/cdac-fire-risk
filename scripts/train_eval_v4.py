"""Train and evaluate v4 models with an evaluation that survives review (roadmap section B).

- train 2021-22 (balanced, date-matched at-risk negatives) -> test 2023 at true prevalence (weights)
- date-matched training cannot learn seasonality, so scores are prior-corrected with a PER-MONTH
  prior estimated from 2021-22 at-risk cell-days; the corrected probability is the full-year risk score
- models in one loop: logistic regression, random forest, sklearn HistGradientBoosting, XGBoost,
  plus monthly climatology and CEMS FWI (t-1, when data/v4/cems_fwi_v4.csv exists) as baselines
- metrics: ROC-AUC, PR-AUC (vs prevalence), Brier skill score vs climatology, top-10%-area capture,
  95% CIs and paired differences vs MAIN_MODEL from a 1°-block bootstrap
- within-day discrimination: random vs spatial-block CV AUC on the date-matched training years
- grouped ablation and grouped permutation importance with MAIN_MODEL

Run from repo root:  python scripts/train_eval_v4.py   -> results/v4/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build_features_v4 import FEATURE_GROUPS  # noqa: E402
from build_labels_v4 import OUT, SEED, START, TEST_YEAR  # noqa: E402

RES_DIR = Path("results/v4")
N_BOOT = 500
BLOCK_DEG = 1.0
ABLATION = ["weather_t1", "calendar", "antecedent", "fire_danger", "anomalies", "vegetation_sar", "landscape",
            "human", "forest_edge", "fire_history", "fire_context"]
ALL = [f for g in FEATURE_GROUPS.values() for f in g]
MAIN_MODEL = None  # chosen by select_main_model() on spatial folds of the training years, never on 2023


def xgb_params():
    """Tuned on spatial folds of the training years by tune_v4.py, else the defaults."""
    f = RES_DIR / "best_params_xgboost.json"
    if f.exists():
        return json.load(open(f))
    return {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}


def models():
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
    return {
        "logistic": make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=5000)),
        "random_forest": make_pipeline(imp(), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
        "hist_gb": HistGradientBoostingClassifier(random_state=SEED),
        "xgboost": XGBClassifier(**xgb_params(), random_state=SEED, n_jobs=-1),
    }


def monthly_prior(years):
    """Onset rate among at-risk cell-days per calendar month, from build_labels_v4's table."""
    t = pd.read_csv(OUT / "at_risk_by_month.csv")
    t = t[t.year.isin(years)].groupby("month")[["onsets", "at_risk"]].sum()
    return (t.onsets / t.at_risk).to_dict()


def prior_correct(p, pi_train, pi_true):
    """King & Zeng odds correction from the balanced training prior to the true prior."""
    p = np.clip(p, 1e-6, 1 - 1e-6)  # trees can output exactly 0/1
    odds = p / (1 - p) * (pi_true / (1 - pi_true)) / (pi_train / (1 - pi_train))
    return odds / (1 + odds)


def top_area_capture(y, score, w, frac=0.10):
    o = np.argsort(-score)
    area = np.cumsum(w[o]) / w.sum()
    return y[o][area <= frac].sum() / y.sum()  # positives have weight 1


def metrics(y, score, w, clim=None):
    """score is a probability when clim (climatology probability) is given -> adds Brier skill score."""
    m = {"roc_auc": roc_auc_score(y, score, sample_weight=w),
         "pr_auc": average_precision_score(y, score, sample_weight=w),
         "top10_capture": top_area_capture(y, score, w)}
    if clim is not None:
        m["brier"] = brier_score_loss(y, score, sample_weight=w)
        m["brier_skill_vs_climatology"] = 1 - m["brier"] / brier_score_loss(y, clim, sample_weight=w)
    return m


def block_bootstrap(test, scores, rng):
    """95% CIs per model and paired differences vs MAIN_MODEL, resampling 1° blocks."""
    blocks = test.block.to_numpy()
    uniq = np.unique(blocks)
    idx_by_block = {b: np.flatnonzero(blocks == b) for b in uniq}
    y, w = test.fire.to_numpy(), test.weight.to_numpy()
    rows = []
    for _ in range(N_BOOT):
        ix = np.concatenate([idx_by_block[b] for b in rng.choice(uniq, len(uniq))])
        if y[ix].sum() == 0:
            continue
        rows.append({(n, k): v for n, s in scores.items()
                     for k, v in metrics(y[ix], s[ix], w[ix]).items() if k != "top10_capture"})
    b = pd.DataFrame(rows)
    out = []
    for n in scores:
        for k in ("roc_auc", "pr_auc"):
            lo, hi = np.percentile(b[(n, k)], [2.5, 97.5])
            d = b[(MAIN_MODEL, k)] - b[(n, k)]
            out.append({"model": n, "metric": k, "ci_low": lo, "ci_high": hi,
                        "main_minus_model_ci_low": np.percentile(d, 2.5),
                        "main_minus_model_ci_high": np.percentile(d, 97.5)})
    return pd.DataFrame(out)


def select_main_model(train, feats):
    """Spatial-block CV AUC (training years only) for every model; the best becomes MAIN_MODEL."""
    folds = list(GroupKFold(5).split(train[feats], train.fire, train.block))
    out = []
    for name in models():
        aucs = [roc_auc_score(train.fire.iloc[va], models()[name].fit(
                    train[feats].iloc[tr], train.fire.iloc[tr]).predict_proba(train[feats].iloc[va])[:, 1])
                for tr, va in folds]
        out.append({"model": name, "spatial_cv_auc_mean": np.mean(aucs), "spatial_cv_auc_sd": np.std(aucs)})
    out = pd.DataFrame(out).sort_values("spatial_cv_auc_mean", ascending=False)
    return out.iloc[0].model, out


def cv_compare(train, feats):
    """Within-day discrimination: negatives are date-matched, so season cannot help here."""
    X, y = train[feats], train.fire
    out = []
    for name, cv, groups in [("random_kfold", KFold(5, shuffle=True, random_state=SEED), None),
                             ("spatial_block_1deg", GroupKFold(5), train.block)]:
        aucs = []
        for tr, va in cv.split(X, y, groups):
            m = models()[MAIN_MODEL].fit(X.iloc[tr], y.iloc[tr])
            aucs.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        out.append({"cv": name, "roc_auc_mean": np.mean(aucs), "roc_auc_sd": np.std(aucs)})
    return pd.DataFrame(out)


def group_importance(model, test, feats, correct, rng):
    y, w = test.fire.to_numpy(), test.weight.to_numpy()
    base = roc_auc_score(y, correct(model.predict_proba(test[feats])[:, 1]), sample_weight=w)
    out = []
    for g, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(5):
            Xp = test[feats].copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]  # permute the whole group jointly
            drops.append(base - roc_auc_score(y, correct(model.predict_proba(Xp)[:, 1]), sample_weight=w))
        out.append({"group": g, "auc_drop_mean": np.mean(drops), "auc_drop_sd": np.std(drops)})
    return pd.DataFrame(out).sort_values("auc_drop_mean", ascending=False)


if __name__ == "__main__":
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(OUT / "features_v4.csv", parse_dates=["date"])
    df["block"] = (np.floor(df.lat / BLOCK_DEG).astype(int).astype(str) + "_"
                   + np.floor(df.lon / BLOCK_DEG).astype(int).astype(str))
    train, test = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    assert train.date.dt.year.max() < TEST_YEAR <= test.date.dt.year.min()
    y_te, w_te = test.fire.to_numpy(), test.weight.to_numpy()
    pi_train = train.fire.mean()  # 0.5 on every date (one negative per positive)
    prior = monthly_prior(range(START.year, TEST_YEAR))
    clim = test.date.dt.month.map(prior).to_numpy()
    correct = lambda p: prior_correct(p, pi_train, clim)  # noqa: E731
    print(f"train prior {pi_train:.3f}, test weighted prevalence {np.average(y_te, weights=w_te):.5f}")
    print("monthly prior (2021-22):", {k: round(v, 5) for k, v in prior.items()})

    MAIN_MODEL, sel = select_main_model(train, ALL)
    sel.to_csv(RES_DIR / "model_selection_spatial_cv.csv", index=False)
    print(sel.round(4).to_string(index=False), f"\nmain model: {MAIN_MODEL}")

    rows, scores = [{"model": "climatology_monthly", **metrics(y_te, clim, w_te, clim)}], {}
    scores["climatology_monthly"] = clim
    for name, m in models().items():
        m.fit(train[ALL], train.fire)
        scores[name] = correct(m.predict_proba(test[ALL])[:, 1])
        rows.append({"model": name, **metrics(y_te, scores[name], w_te, clim)})
        if name == MAIN_MODEL:
            main = m

    fwi_path = OUT / "cems_fwi_v4.csv"  # columns: cell_id, date, fwi[, ffmc, dmc, dc, isi, bui]
    if fwi_path.exists():
        fwi = pd.read_csv(fwi_path, parse_dates=["date"])
        fwi["date"] = fwi.date + pd.Timedelta(days=1)  # FWI of day t-1 is known on day t
        t = test.merge(fwi, on=["cell_id", "date"], how="left")
        for c in [c for c in fwi.columns if c not in ("cell_id", "date")]:
            s = t[c].fillna(t[c].median()).to_numpy()
            scores[f"cems_{c}"] = s
            rows.append({"model": f"cems_{c}", **metrics(y_te, s, w_te)})
    else:
        print(f"note: {fwi_path} not found, FWI baseline skipped")

    res = pd.DataFrame(rows)
    res["prevalence"] = np.average(y_te, weights=w_te)
    res.to_csv(RES_DIR / "metrics.csv", index=False)
    print(res.round(4).to_string(index=False))

    ci = block_bootstrap(test, scores, rng)
    ci.to_csv(RES_DIR / "bootstrap_ci.csv", index=False)
    print(ci.round(4).to_string(index=False))

    cv = cv_compare(train, ALL)
    cv.to_csv(RES_DIR / "cv_random_vs_spatial.csv", index=False)
    print(cv.round(4).to_string(index=False))

    abl, used = [], []
    for g in ABLATION:
        used += FEATURE_GROUPS[g]
        m = models()[MAIN_MODEL].fit(train[used], train.fire)
        abl.append({"added_group": g, "n_features": len(used),
                    **metrics(y_te, correct(m.predict_proba(test[used])[:, 1]), w_te, clim)})
    for g in ["fire_history", "fire_context", "forest_edge"]:  # leave-one-group-out for the new drivers
        keep = [f for f in ALL if f not in FEATURE_GROUPS[g]]
        m = models()[MAIN_MODEL].fit(train[keep], train.fire)
        abl.append({"added_group": f"all_except_{g}", "n_features": len(keep),
                    **metrics(y_te, correct(m.predict_proba(test[keep])[:, 1]), w_te, clim)})
    pd.DataFrame(abl).to_csv(RES_DIR / "ablation.csv", index=False)
    print(pd.DataFrame(abl).round(4).to_string(index=False))

    gi = group_importance(main, test, ALL, correct, rng)
    gi.to_csv(RES_DIR / "group_importance.csv", index=False)
    print(gi.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(4, 4))
    for name in ["climatology_monthly", *models()]:
        # weighted bins: test negatives are subsampled, so frequencies must use the weights
        b = pd.DataFrame({"y": y_te, "p": scores[name], "w": w_te,
                          "bin": pd.qcut(scores[name], 10, labels=False, duplicates="drop")})
        g = b.groupby("bin")
        fx = g.apply(lambda d: np.average(d.p, weights=d.w))
        fy = g.apply(lambda d: np.average(d.y, weights=d.w))
        ax.plot(fx, fy, marker="o", ms=3, label=name)
    ax.plot([0, max(ax.get_xlim()[1], 0.01)], [0, max(ax.get_xlim()[1], 0.01)], "k--", lw=0.8)
    ax.set(xlabel="predicted probability (prior-corrected)", ylabel="observed frequency",
           title="Reliability, 2023 test")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES_DIR / "reliability_v4.png", dpi=200)
    print(f"results in {RES_DIR}/")
