"""
train_model.py - supervised "model potential" (phase 2).

1. Model selection on TRAINING rows only: time-ordered, dealer-grouped CV
   (GroupKFold by dealer × forward-chaining cut-offs). Candidates: Ridge, HistGradientBoosting.
2. Fit the chosen model on all training rows.
3. evaluate_once(): the held-out test set (last 6 months, unseen dealers) is read ONCE.
   Model vs two baselines at row level and decision level (dealer 6-month totals in TRY).
4. Drivers (permutation importance, partial dependence), built-in relationship PASS/FAIL,
   residual breakdowns, top-10 dealer misses.
5. Cost-based flag band (expected cost of flagging at bands 5–40%).
6. Dashboard potential by cross-fitting (GroupKFold by dealer on all 24 months) ->
   models/crossfit_potential.csv and data/predictions.csv (segment columns filled by segment.py).

Run after split.py:  python scripts/train_model.py
Phase 3: python scripts/train_model.py --save-only   (saves models/potential_model.joblib +
         feature_spec.json for the agent; no test evaluation, lock untouched)
"""
import json
import os
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

t0 = time.time()
ROOT, MODELS = C.ROOT, C.MODELS
SAVE_ONLY = "--save-only" in sys.argv
if os.path.exists(C.LOCK) and not SAVE_ONLY:   # refuse before touching anything: the test set may be used only once
    sys.exit("Test set already evaluated (models/test_evaluated.lock exists). Re-run split.py to start a new experiment.")
CATS = C.CATS
WHITE = ["Refrigerator", "Washing machine", "Dishwasher", "Oven/Cooker"]

# ----------------------------------------------------------------------------- flag cost assumptions (TRY)
COST_REVIEW = 20_000         # every flag triggers a short review: area manager half-day + analyst prep + dealer meeting
COST_MISSED_OVER = 150_000   # missed over-target: demotivated dealer, lost bonus trust, churn risk
COST_MISSED_UNDER = 60_000   # missed under-target: bonuses paid on a soft target
PRIOR_OVER, PRIOR_UNDER = 0.15, 0.15          # share of mis-set targets, from phase 1 rule screening
SIZE_OVER, SIZE_UNDER, SIZE_FAIR = (1.30, 1.80), (0.50, 0.75), (0.90, 1.10)
BANDS = np.round(np.arange(0.05, 0.401, 0.01), 2)

PHASE1_W = {"households": 0.40, "income": 0.30, "housing": 0.20, "rivals_inv": 0.10}
RULE_OVER, RULE_UNDER = 1.25, 0.80

checks = []


def check(cond, msg):
    checks.append({"check": msg, "pass": bool(cond)})
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    return cond


# ----------------------------------------------------------------------------- models
NUM_RIDGE = [f for f in C.NUMERIC if f != "month_of_year"]


def make_model(cfg):
    if cfg["model"] == "ridge":
        pre = ColumnTransformer([("num", StandardScaler(), NUM_RIDGE),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "month_of_year"])])
        return C.OffsetRegressor(Pipeline([("pre", pre), ("reg", Ridge(alpha=cfg["alpha"]))]))
    pre = ColumnTransformer([("cat", OrdinalEncoder(categories=[CATS]), ["category"]),
                             ("num", "passthrough", C.NUMERIC)])
    reg = HistGradientBoostingRegressor(max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
                                        min_samples_leaf=cfg["min_samples_leaf"], max_iter=cfg["max_iter"],
                                        l2_regularization=1.0, categorical_features=[0], random_state=C.SEED)
    return C.OffsetRegressor(Pipeline([("pre", pre), ("reg", reg)]))


GRID = [{"model": "ridge", "alpha": a} for a in (0.1, 1.0, 10.0, 100.0)] + [
    {"model": "hgb", "max_depth": d, "learning_rate": lr, "min_samples_leaf": leaf, "max_iter": 400}
    for d in (3, 5) for lr in (0.05, 0.1) for leaf in (150, 400)]


def name(cfg):
    if cfg["model"] == "ridge":
        return f"Ridge(alpha={cfg['alpha']})"
    return f"HGB(depth={cfg['max_depth']}, lr={cfg['learning_rate']}, leaf={cfg['min_samples_leaf']})"


def dealer_metrics(df, pred_col, act_col):
    g = df.groupby("dealer_id")[[pred_col, act_col]].sum()
    err = g[pred_col] - g[act_col]
    return {"WAPE": float(err.abs().sum() / g[act_col].sum()), "MAE_TRY": float(err.abs().mean()),
            "R2": float(r2_score(g[act_col], g[pred_col])),
            "within_15pct": float((err.abs() / g[act_col] <= 0.15).mean())}


# ============================================================================= 0. --save-only (phase 3)
if SAVE_ONLY:
    # Save the callable potential model for the agent WITHOUT touching the test set again:
    # no evaluation, no metrics, the lock file is only checked, never written.
    import hashlib
    if not os.path.exists(C.LOCK):
        sys.exit("--save-only needs the finished phase 2 run (models/test_evaluated.lock); run the full pipeline first.")
    lock_hash = hashlib.sha256(open(C.LOCK, "rb").read()).hexdigest()
    sel = json.load(open(os.path.join(MODELS, "selection.json"), encoding="utf-8"))
    allp = C.load_panel("all")                       # allowed only after the one test evaluation
    final = make_model(sel["config"]).fit(allp[C.FEATURES], allp.y)
    # district cross-fitting: a tree fitted on all rows partly memorises the (unobserved) quality of
    # the dealers it saw, so a what-if on an existing district uses a model that never saw that district,
    # and a brand-new catchment uses the average of the 5 fold models.
    dists = np.array(sorted(allp.district_id.unique()))
    fold_models, district_fold = [], {}
    for k, (tr_i, va_i) in enumerate(GroupKFold(5).split(dists, groups=dists)):
        trm = allp.district_id.isin(dists[tr_i]).values
        fold_models.append(make_model(sel["config"]).fit(allp.loc[trm, C.FEATURES], allp.loc[trm, "y"]))
        district_fold.update({d: k for d in dists[va_i]})
    version = "phase2-v2"
    pd_ref = allp[C.FEATURES].sample(1500, random_state=C.SEED).reset_index(drop=True)   # reference rows for average effects
    joblib.dump({"model": final, "fold_models": fold_models, "district_fold": district_fold, "pd_ref": pd_ref, "config": sel["config"],
                 "smearing_factor": sel["smearing_factor"], "features": C.FEATURES, "version": version},
                os.path.join(MODELS, "potential_model.joblib"))
    spec = {
        "model_version": version, "model": sel["chosen"], "config": sel["config"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_rows": int(len(allp)), "training_dealers": int(allp.dealer_id.nunique()),
        "training_months": [allp.month.min(), allp.month.max()],
        "target": "log1p(real sales, Nov-2024 TRY) per dealer x month x category; nominal = expm1(pred) x smearing x CPI/100",
        "smearing_factor": sel["smearing_factor"],
        "note": "Hyper-parameters chosen by CV in phase 2. what-if predictions use 5 models cross-fitted by DISTRICT on all "
                "rows: an existing district is predicted by the model that never saw it; a new catchment by the mean (log scale) "
                "of the 5. 'model' (fit on all rows) is kept for reference only. Held-out metrics in metrics.json come from the "
                "phase 2 model trained on training rows only.",
        "features": {f: ({"type": "categorical", "values": C.CATS} if f == "category" else
                         {"type": "integer" if f in ("urban_flag", "month_of_year") else "float",
                          "min": float(allp[f].min()), "max": float(allp[f].max()),
                          "p01": float(allp[f].quantile(0.01)), "p99": float(allp[f].quantile(0.99))})
                     for f in C.FEATURES},
    }
    with open(os.path.join(MODELS, "feature_spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    assert hashlib.sha256(open(C.LOCK, "rb").read()).hexdigest() == lock_hash, "lock file changed"
    print(f"saved models/potential_model.joblib + feature_spec.json ({version}, {len(allp)} rows); test lock untouched")
    sys.exit(0)

# ============================================================================= 1. selection (train only)
print("== 1. Model selection - time-ordered, dealer-grouped CV inside the training set")
train = C.load_panel("train")
sp = C.load_split()
check(not train.dealer_id.isin(sp["test_dealers"]).any(), "no test dealer in training rows")
check(train.month_idx.max() <= 17, "no test month (May–Oct 2026) in training rows")
check(not set(C.FEATURES) & set(C.FORBIDDEN), "no dropped / leaky column among features")

dealer_ids = np.array(sorted(train.dealer_id.unique()))
folds = []
for tr_i, va_i in GroupKFold(5).split(dealer_ids, groups=dealer_ids):
    trd, vad = set(dealer_ids[tr_i]), set(dealer_ids[va_i])
    for cut in (9, 12, 15):
        tr_m = (train.dealer_id.isin(trd) & (train.month_idx < cut)).values
        va_m = (train.dealer_id.isin(vad) & train.month_idx.between(cut, cut + 2)).values
        folds.append((tr_m, va_m))
check(all(not (train[va].dealer_id.isin(train[tr].dealer_id.unique())).any() for tr, va in folds),
      "CV validation dealers never appear in the same fold's training rows")
check(all(train[va].month_idx.min() > train[tr].month_idx.max() for tr, va in folds),
      "CV validation months always come after the fold's training months (forward-chaining)")

X, y = train[C.FEATURES], train.y.values
cv_rows, oof_store = [], {}
for cfg in GRID:
    maes, oof = [], np.full(len(train), np.nan)
    for tr, va in folds:
        p_va = make_model(cfg).fit(X[tr], y[tr]).predict(X[va])
        oof[va] = p_va
        maes.append(mean_absolute_error(y[va], p_va))
    oof_store[name(cfg)] = oof
    # decision-level check: dealer × 3-month totals, retransformed with a factor from the out-of-fold rows
    k = train.real_sales.values[~np.isnan(oof)].sum() / np.expm1(oof[~np.isnan(oof)]).sum()
    wapes = []
    for tr, va in folds:
        g = train[va].assign(pred=np.expm1(oof[va]) * k).groupby("dealer_id")[["pred", "real_sales"]].sum()
        wapes.append(float((g.pred - g.real_sales).abs().sum() / g.real_sales.sum()))
    cv_rows.append({"config": name(cfg), **cfg, "cv_row_MAE_log": float(np.mean(maes)),
                    "cv_dealer_WAPE": float(np.mean(wapes)), "cv_dealer_WAPE_sd": float(np.std(wapes))})
    print(f"   {name(cfg):<40} row MAE(log) {np.mean(maes):.4f}   dealer WAPE {np.mean(wapes):.3%}")
cv = pd.DataFrame(cv_rows).sort_values("cv_row_MAE_log")
best = cv.iloc[0]
best_cfg = {k: best[k] for k in ("model", "alpha", "max_depth", "learning_rate", "min_samples_leaf", "max_iter")
            if k in best and pd.notna(best[k])}
for k in ("max_depth", "min_samples_leaf", "max_iter"):
    if k in best_cfg:
        best_cfg[k] = int(best_cfg[k])
best_ridge = cv[cv.model == "ridge"].iloc[0]
print(f"   -> chosen: {best.config} (lowest CV row MAE on log scale; best Ridge {best_ridge.cv_row_MAE_log:.4f})")

oof = oof_store[best.config]
mask = ~np.isnan(oof)
K_SMEAR = float(train.real_sales.values[mask].sum() / np.expm1(oof[mask]).sum())   # retransformation factor
selection = {"chosen": best.config, "config": best_cfg, "smearing_factor": K_SMEAR,
             "selected_at": datetime.now().isoformat(timespec="seconds"),
             "cv": cv.drop(columns=[c for c in ("alpha", "max_depth", "learning_rate", "min_samples_leaf", "max_iter")
                                    if c in cv]).to_dict(orient="records"),
             "folds": {"n": len(folds), "dealer_groups": 5, "cutoffs_month_idx": [9, 12, 15], "validation_window": 3}}
with open(os.path.join(MODELS, "selection.json"), "w", encoding="utf-8") as fh:
    json.dump(selection, fh, indent=2)
check(not os.path.exists(C.LOCK), "model chosen before the test set was opened (no lock yet)")

# ============================================================================= 2. final fit on all training rows
model = make_model(best_cfg).fit(X, y)
joblib.dump({"model": model, "config": best_cfg, "smearing_factor": K_SMEAR, "features": C.FEATURES},
            os.path.join(MODELS, "model.joblib"))

# ============================================================================= 3. one-time test evaluation
print("\n== 3. Held-out test (last 6 months, unseen dealers) - evaluated ONCE")
test = C.evaluate_once()
check(os.path.exists(C.LOCK), "lock file written at the moment the test set was opened")
check(set(test.dealer_id) == set(sp["test_dealers"]) and test.month_idx.min() == 18, "test rows = test dealers × May–Oct 2026")
test["pred_log"] = model.predict(test[C.FEATURES])
test["pred_real"] = np.expm1(test.pred_log) * K_SMEAR

# baseline (a): phase 1 rule - regional real sales (same month last year, training dealers) × PI share
dd = C.dealer_catchment()


def mm(s):
    return (s - s.min()) / (s.max() - s.min())


dd["pi"] = 100 * (PHASE1_W["households"] * mm(dd.households_c) + PHASE1_W["income"] * mm(dd.income_index)
                  + PHASE1_W["housing"] * mm(dd.new_housing_12m_c) + PHASE1_W["rivals_inv"] * (1 - mm(dd.rival_stores_per_10k_hh)))
pi = dd.set_index("dealer_id").pi
test["ly_idx"] = test.month_idx - 12
tr_pi = train.assign(pi=train.dealer_id.map(pi))
reg_sales = tr_pi.groupby(["region", "category", "month_idx"]).real_sales.sum()
reg_pi = tr_pi.drop_duplicates("dealer_id").groupby("region").pi.sum()
test["base_rule"] = [reg_sales[(r, c, m)] * pi[d] / reg_pi[r] for r, c, m, d in
                     zip(test.region, test.category, test.ly_idx, test.dealer_id)]
# baseline (b): peer average - province × category × month-of-year real sales per household × households
prov_rate = (train.groupby(["province", "category", "month_idx"]).real_sales.sum()
             / train.drop_duplicates(["dealer_id", "category", "month_idx"]).groupby(["province", "category", "month_idx"]).households_c.sum())
test["base_peer"] = [prov_rate[(p, c, m)] * h for p, c, m, h in zip(test.province, test.category, test.ly_idx, test.households_c)]

to_try = test.cpi_index / 100
test["actual_try"] = test.real_sales * to_try
res = {}
for key, col in [("model", "pred_real"), ("baseline_phase1_rule", "base_rule"), ("baseline_peer_average", "base_peer")]:
    test[col + "_try"] = test[col] * to_try
    res[key] = {"row_MAE_log": float(mean_absolute_error(test.y, np.log1p(test[col]))),
                "row_R2_log": float(r2_score(test.y, np.log1p(test[col]))),
                **dealer_metrics(test, col + "_try", "actual_try")}
tbl = pd.DataFrame(res).T
print(tbl.round(4).to_string())
beats = res["model"]["WAPE"] < min(res["baseline_phase1_rule"]["WAPE"], res["baseline_peer_average"]["WAPE"]) and \
    res["model"]["row_MAE_log"] < min(res["baseline_phase1_rule"]["row_MAE_log"], res["baseline_peer_average"]["row_MAE_log"])
print(f"   model beats both baselines on held-out data: {beats}")

# ============================================================================= 4. drivers, relationships, errors
print("\n== 4. Drivers and built-in relationships")
pi_res = permutation_importance(model, test[C.FEATURES], test.y,
                                scoring=lambda est, X_, y_: -mean_absolute_error(y_, est.predict(X_)),
                                n_repeats=10, random_state=C.SEED)
importance = sorted([{"feature": f, "importance": float(m), "sd": float(s)}
                     for f, m, s in zip(C.FEATURES, pi_res.importances_mean, pi_res.importances_std)],
                    key=lambda r: -r["importance"])
for r in importance:
    print(f"   {r['feature']:<32} {r['importance']:.4f}")

ref = train.sample(2500, random_state=C.SEED)[C.FEATURES].reset_index(drop=True)


def pd_curve(feature, grid, category=None, extra=None):
    out = []
    for v in grid:
        Xr = ref.copy()
        Xr[feature] = v
        if extra:
            for f2, fn in extra.items():
                Xr[f2] = fn(v)
        if category:
            Xr["category"] = category
        out.append(float(model.predict(Xr).mean()))
    return np.array(out)


def q(f, lo=0.05, hi=0.95, n=15):
    return np.linspace(train[f].quantile(lo), train[f].quantile(hi), n)


def slope(xs, ys):
    return float(np.polyfit(xs, ys, 1)[0])


g_hh, g_inc, g_rd, g_hs = q("log_households_c"), q("income_index"), q("rival_stores_per_10k_hh"), q("avg_household_size")
g_nh = q("new_housing_lag1_3_per_1000hh")
g_temp = np.linspace(10, 31, 22)
nh_ratio = (train.new_housing_12m_per_1000hh / train.new_housing_lag1_3_per_1000hh).median()
nh_extra = {"new_housing_12m_per_1000hh": lambda v: v * nh_ratio}   # "more new homes" moves both housing features

pdp = {
    "income_index": {"x": g_inc.tolist(), "y": pd_curve("income_index", g_inc).tolist()},
    "new_housing_lag1_3_per_1000hh": {"x": g_nh.tolist(), "y": pd_curve("new_housing_lag1_3_per_1000hh", g_nh, extra=nh_extra).tolist()},
    "rival_stores_per_10k_hh": {"x": g_rd.tolist(), "y": pd_curve("rival_stores_per_10k_hh", g_rd).tolist()},
    "avg_temp_c (Air conditioner)": {"x": g_temp.tolist(), "y": pd_curve("avg_temp_c", g_temp, "Air conditioner").tolist()},
    "avg_temp_c (other categories)": {"x": g_temp.tolist(), "y": pd_curve("avg_temp_c", g_temp, "Refrigerator").tolist()},
    "log_households_c": {"x": g_hh.tolist(), "y": pd_curve("log_households_c", g_hh).tolist()},
}
by_cat = {c: {"income": slope(g_inc / 100, pd_curve("income_index", g_inc, c)),
              "housing": slope(g_nh, pd_curve("new_housing_lag1_3_per_1000hh", g_nh, c, nh_extra)),
              "hh_size": slope(g_hs, pd_curve("avg_household_size", g_hs, c))} for c in CATS}
tv_months = {mo: float(pd_curve("month_of_year", [mo], "TV")[0]) for mo in range(1, 13)}

# dealer-level test residuals vs the generator's hidden truth (opened only now, for verification)
truth = pd.read_csv(os.path.join(ROOT, "truth", "hidden_truth.csv"), encoding="utf-8-sig").set_index("dealer_id")
gd = test.groupby("dealer_id")[["pred_real_try", "actual_try"]].sum()
gd["log_resid"] = np.log(gd.actual_try / gd.pred_real_try)
gd["log_q"] = np.log(truth.quality.reindex(gd.index))
gd["log_f"] = np.log(truth.target_factor_y2.reindex(gd.index))
q_corr = float(np.corrcoef(gd.log_resid, gd.log_q)[0, 1])
f_corr = float(np.corrcoef(gd.log_resid, gd.log_f)[0, 1])

hh_el = slope(np.array(pdp["log_households_c"]["x"]), np.array(pdp["log_households_c"]["y"]))
rd_y = np.array(pdp["rival_stores_per_10k_hh"]["y"])
half = len(g_rd) // 2
rd_s1, rd_s2 = slope(g_rd[:half + 1], rd_y[:half + 1]), slope(g_rd[half:], rd_y[half:])
ac = dict(zip(g_temp.round(1), pdp["avg_temp_c (Air conditioner)"]["y"]))
ac_y = np.array(pdp["avg_temp_c (Air conditioner)"]["y"])
ac_hot = ac_y[g_temp >= 29].mean() - ac_y[(g_temp >= 23) & (g_temp <= 24)].mean()
ac_cool = ac_y[(g_temp >= 23) & (g_temp <= 24)].mean() - ac_y[g_temp <= 14].mean()
oth_y = np.array(pdp["avg_temp_c (other categories)"]["y"])
inc_hi = np.mean([by_cat[c]["income"] for c in ("Dishwasher", "Air conditioner", "TV")])
inc_lo = np.mean([by_cat[c]["income"] for c in ("Refrigerator", "Washing machine", "Oven/Cooker")])
nh_white = np.mean([by_cat[c]["housing"] for c in WHITE])
nh_other = np.mean([abs(by_cat[c]["housing"]) for c in ("TV", "Air conditioner", "Small appliances")])
hs_wm_ref = np.mean([by_cat[c]["hh_size"] for c in ("Washing machine", "Refrigerator")])
hs_other = np.mean([abs(by_cat[c]["hh_size"]) for c in CATS if c not in ("Washing machine", "Refrigerator")])
tv_peak = np.mean([tv_months[11], tv_months[12]]) - np.mean([tv_months[m] for m in range(1, 11)])

REL = [
    ("R1 Households: sales ∝ households^0.9 (slightly concave)",
     f"PD elasticity of sales w.r.t. households = {hh_el:.2f} (built in 0.90)", 0.6 < hh_el < 1.05),
    ("R2 Income raises sales, more for Dishwasher / AC / TV",
     f"income slope {inc_hi:.2f} (DW/AC/TV) vs {inc_lo:.2f} (Ref/WM/Oven)", inc_lo > 0 and inc_hi > 1.3 * inc_lo),
    ("R3 New housing (1–3 month lag) raises white goods only",
     f"housing slope {nh_white:.3f} (Ref/WM/DW/Oven) vs |{nh_other:.3f}| (TV/AC/Small)", nh_white > 0 and nh_white > 2 * nh_other),
    ("R4 Rival density lowers sales, diminishing (log)",
     f"direction: PD falls by {rd_y[0] - rd_y[-1]:.2f} log pts across the range (slope {rd_s1:.3f} low vs {rd_s2:.3f} high density); "
     f"diminishing shape {'found' if abs(rd_s1) > abs(rd_s2) else 'NOT resolved - model sees a roughly straight decline'}",
     rd_s1 < 0 and rd_s2 < 0),
    ("R5 Larger households raise Washing machine & Refrigerator",
     f"hh-size slope {hs_wm_ref:.2f} (WM/Ref) vs |{hs_other:.2f}| (others)", hs_wm_ref > 0 and hs_wm_ref > 1.5 * hs_other),
    ("R6 AC sales rise strongly above ~24°C",
     f"AC: +{ac_hot:.2f} log pts from 24°C to ≥29°C vs +{ac_cool:.2f} from ≤14°C to 24°C; other cats range {oth_y.max() - oth_y.min():.2f}",
     ac_hot > 0.8 and ac_hot > 3 * max(ac_cool, 0.05) and (oth_y.max() - oth_y.min()) < 0.25 * ac_hot),
    ("R7 TV peaks in November / December",
     f"TV Nov–Dec PD {tv_peak:+.2f} log pts vs Jan–Oct", tv_peak > 0.2),
    ("R9 Unobserved dealer quality creates the gaps",
     f"corr(test dealer residual, hidden quality) = {q_corr:.2f}; residual sd = {gd.log_resid.std():.2f}", q_corr > 0.6),
    ("R10 Targets do not drive sales (model ignores them)",
     f"corr(test dealer residual, hidden target factor) = {f_corr:.2f}", abs(f_corr) < 0.4),
]
relationships = [{"relationship": a, "evidence": b, "pass": bool(c)} for a, b, c in REL]
for r in relationships:
    print(f"   {'PASS' if r['pass'] else 'FAIL'}  {r['relationship']:<58} {r['evidence']}")

# residual breakdowns (row level, held-out test)
test["resid_log"] = np.log1p(test.real_sales) - np.log1p(test.pred_real)


def breakdown(col):
    g = test.groupby(col).agg(actual=("actual_try", "sum"), pred=("pred_real_try", "sum"),
                              mean_log_resid=("resid_log", "mean"), mae_log=("resid_log", lambda s: s.abs().mean()))
    g["bias_pct"] = g.actual / g.pred - 1
    return [{"key": str(k), **{c: float(v) for c, v in r.items()}} for k, r in g.iterrows()]


errors = {"province": breakdown("province"), "category": breakdown("category"), "month": breakdown("month")}

# top 10 dealer-level misses with a likely reason (no hidden truth used here)
dl = test.groupby("dealer_id").agg(actual=("actual_try", "sum"), pred=("pred_real_try", "sum")).reset_index()
dl["pct_err"] = dl.actual / dl.pred - 1
cat_feats = dd.set_index("dealer_id")[["households_c", "income_index", "new_housing_12m_c", "rival_stores_per_10k_hh",
                                      "avg_household_size"]]
cat_feats["new_housing_12m_c"] = cat_feats.new_housing_12m_c / cat_feats.households_c * 1000
trn = cat_feats.loc[sp["train_dealers"]]
z = (cat_feats - trn.mean()) / trn.std()
labels = {"households_c": "catchment size", "income_index": "income", "new_housing_12m_c": "new-housing rate",
          "rival_stores_per_10k_hh": "rival density", "avg_household_size": "household size"}
names = C.read("dealers.csv").set_index("dealer_id")
misses = []
for _, r in dl.reindex(dl.pct_err.abs().sort_values(ascending=False).index).head(10).iterrows():
    zz = z.loc[r.dealer_id]
    ext = zz[zz.abs() > 2]
    if len(ext):
        reason = "Unusual catchment (" + ", ".join(f"{labels[k]} {'high' if v > 0 else 'low'}" for k, v in ext.items()) + \
                 ") - few comparable training dealers"
    elif r.pct_err > 0:
        reason = "Typical catchment but sells far more - strong dealer execution the catchment can't show"
    else:
        reason = "Typical catchment but sells far less - weak dealer execution / local issue the catchment can't show"
    misses.append({"dealer_id": r.dealer_id, "dealer_name": names.dealer_name[r.dealer_id],
                   "district": dd.set_index("dealer_id").district[r.dealer_id], "actual_try": float(r.actual),
                   "model_try": float(r.pred), "pct_err": float(r.pct_err), "likely_reason": reason})

test_scatter = [{"dealer_id": d, "name": names.dealer_name[d], "pred": float(r.pred), "actual": float(r.actual)}
                for d, r in dl.set_index("dealer_id").iterrows()]
test[["dealer_id", "month", "category", "province", "y", "pred_log", "real_sales", "pred_real", "actual_try",
      "pred_real_try", "base_rule_try", "base_peer_try", "resid_log"]].to_csv(
    os.path.join(MODELS, "test_predictions.csv"), index=False, encoding="utf-8-sig")

# ============================================================================= 5. cost-based flag band
print("\n== 5. Flag band from costs")
eps = np.log(gd.actual_try / gd.pred_real_try).values        # test-set dealer-level error distribution
rng = np.random.default_rng(C.SEED)
N = 40_000
kind = rng.choice(["over", "under", "fair"], size=N, p=[PRIOR_OVER, PRIOR_UNDER, 1 - PRIOR_OVER - PRIOR_UNDER])
r_true = np.where(kind == "over", rng.uniform(*SIZE_OVER, N),
                  np.where(kind == "under", rng.uniform(*SIZE_UNDER, N), rng.uniform(*SIZE_FAIR, N)))
r_hat = r_true * np.exp(rng.choice(eps, N))
curve = []
for b in BANDS:
    f_over, f_under = r_hat > 1 + b, r_hat < 1 - b
    flagged = f_over | f_under
    review = COST_REVIEW * flagged
    missed_over = COST_MISSED_OVER * ((kind == "over") & ~f_over)
    missed_under = COST_MISSED_UNDER * ((kind == "under") & ~f_under)
    curve.append({"band": float(b), "review": float(review.mean()), "missed_over": float(missed_over.mean()),
                  "missed_under": float(missed_under.mean()),
                  "total": float((review + missed_over + missed_under).mean()),
                  "false_flag_rate": float((flagged & (kind == "fair")).sum() / (kind == "fair").sum()),
                  "share_flagged": float(flagged.mean())})
cc = pd.DataFrame(curve)
BAND = float(cc.loc[cc.total.idxmin(), "band"])
print(f"   expected cost per dealer: band 5% ₺{cc.total.iloc[0]:,.0f}, band 40% ₺{cc.total.iloc[-1]:,.0f}, "
      f"minimum ₺{cc.total.min():,.0f} at band {BAND:.0%}")
sens = []
for rev in (10_000, 20_000, 30_000, 50_000):
    tot = [(rev * ((r_hat > 1 + b) | (r_hat < 1 - b)) + COST_MISSED_OVER * ((kind == "over") & ~(r_hat > 1 + b))
            + COST_MISSED_UNDER * ((kind == "under") & ~(r_hat < 1 - b))).mean() for b in BANDS]
    sens.append({"review_cost": rev, "best_band": float(BANDS[int(np.argmin(tot))])})
print("   sensitivity (review cost -> best band):", {s_["review_cost"]: s_["best_band"] for s_ in sens})
band_info = {"band": BAND, "curve": curve, "sensitivity": sens, "costs_try": {"review_per_flag": COST_REVIEW, "missed_over": COST_MISSED_OVER,
             "missed_under": COST_MISSED_UNDER}, "priors": {"over": PRIOR_OVER, "under": PRIOR_UNDER},
             "sizes": {"over": SIZE_OVER, "under": SIZE_UNDER, "fair": SIZE_FAIR},
             "error_distribution": {"n_test_dealers": int(len(eps)), "sd_log": float(eps.std()), "mean_log": float(eps.mean())}}

# ============================================================================= 6. cross-fitted dashboard potential
print("\n== 6. Cross-fitted potential for every dealer (GroupKFold by dealer, all 24 months)")
allp = C.load_panel("all")
ad = np.array(sorted(allp.dealer_id.unique()))
allp["pot_log"] = np.nan
for tr_i, va_i in GroupKFold(5).split(ad, groups=ad):
    trm, vam = allp.dealer_id.isin(ad[tr_i]).values, allp.dealer_id.isin(ad[va_i]).values
    m_ = make_model(best_cfg).fit(allp.loc[trm, C.FEATURES], allp.loc[trm, "y"])
    allp.loc[vam, "pot_log"] = m_.predict(allp.loc[vam, C.FEATURES])
allp["potential_try"] = np.expm1(allp.pot_log) * K_SMEAR * allp.cpi_index / 100
allp[["dealer_id", "month", "category", "potential_try"]].round(0).to_csv(
    os.path.join(MODELS, "crossfit_potential.csv"), index=False, encoding="utf-8-sig")

sales = C.read("monthly_sales.csv")
months = sorted(sales.month.unique())
last12 = months[-12:]
s12 = sales[sales.month.isin(last12)].groupby("dealer_id")[["target_try", "actual_try"]].sum()
pot12 = allp[allp.month.isin(last12)].groupby("dealer_id").potential_try.sum()
pr = dd.set_index("dealer_id")[["region"]].join(s12).join(pot12.rename("model_potential_12m_try"))
pr["pi"] = pi
reg = pr.groupby("region").agg(rt=("target_try", "sum"), rpi=("pi", "sum"))
pr = pr.join(reg, on="region")
pr["phase1_fair_target_12m_try"] = pr.rt * pr.pi / pr.rpi
rule_ratio = pr.target_try / pr.phase1_fair_target_12m_try
model_ratio = pr.target_try / pr.model_potential_12m_try
pred = pd.DataFrame({
    "dealer_id": pr.index,
    "model_potential_12m_try": pr.model_potential_12m_try.round(0),
    "target_12m_try": pr.target_try, "actual_12m_try": pr.actual_try,
    "gap_try": (pr.target_try - pr.model_potential_12m_try).round(0),
    "gap_pct": (model_ratio - 1).round(4),
    "phase1_fair_target_12m_try": pr.phase1_fair_target_12m_try.round(0),
    "segment_id": "", "segment_name": "",
    "model_flag": np.where(model_ratio > 1 + BAND, "over", np.where(model_ratio < 1 - BAND, "under", "none")),
    "rule_flag": np.where(rule_ratio > RULE_OVER, "over", np.where(rule_ratio < RULE_UNDER, "under", "none")),
}).reset_index(drop=True)
pred["flags_agree"] = pred.model_flag == pred.rule_flag
pred.to_csv(os.path.join(C.DATA, "predictions.csv"), index=False, encoding="utf-8-sig")
print(f"   model flags: {pred.model_flag.value_counts().to_dict()}   rule flags: {pred.rule_flag.value_counts().to_dict()}"
      f"   agree: {pred.flags_agree.mean():.0%}")
des = truth.designed.reindex(pred.dealer_id).values
for lab, col in (("model", "model_flag"), ("rule", "rule_flag")):
    hit = np.mean([(f == d) if d != "fair" else (f == "none") for f, d in zip(pred[col], des)])
    print(f"   {lab} flags match the generator's designed mis-targeting for {hit:.0%} of dealers")
flag_recovery = {lab: float(np.mean([(f == d) if d != "fair" else (f == "none") for f, d in zip(pred[col], des)]))
                 for lab, col in (("model", "model_flag"), ("rule", "rule_flag"))}

e = pred.set_index("dealer_id").loc["D029"]
check(e.actual_12m_try > e.model_potential_12m_try, f"EMPEROR actual ₺{e.actual_12m_try / 1e6:,.0f}M > model potential ₺{e.model_potential_12m_try / 1e6:,.0f}M")
check(e.model_flag != "over", f"EMPEROR is not over-targeted by the model (ratio {1 + e.gap_pct:.2f})")

# ============================================================================= save
lock = json.load(open(C.LOCK, encoding="utf-8"))
check(lock["evaluations"] == 1, "test set evaluated exactly once")
check(selection["selected_at"] <= lock["evaluated_at"], "model selection timestamp precedes test evaluation")
metrics = {
    "split": {"train_dealers": len(sp["train_dealers"]), "test_dealers": len(sp["test_dealers"]),
              "train_months": sp["train_months"], "test_months": sp["test_months"],
              "train_rows": int(len(train)), "test_rows": int(len(test))},
    "features": C.FEATURES, "dropped": C.FORBIDDEN,
    "selection": {k: selection[k] for k in ("chosen", "config", "smearing_factor", "selected_at", "folds")},
    "cv": selection["cv"],
    "test": res, "model_beats_baselines": bool(beats), "test_evaluated_at": lock["evaluated_at"],
    "importance": importance, "pdp": pdp, "by_category_slopes": by_cat, "tv_month_pd": tv_months,
    "relationships": relationships, "errors": errors, "top_misses": misses, "test_scatter": test_scatter,
    "band": band_info, "flag_recovery_vs_design": flag_recovery, "checks": checks,
    "runtime_s": round(time.time() - t0, 1),
}
with open(os.path.join(MODELS, "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2, ensure_ascii=False, default=float)
print(f"\nSaved models/metrics.json, models/model.joblib, models/crossfit_potential.csv, data/predictions.csv "
      f"({time.time() - t0:.0f}s)")
if not all(c["pass"] for c in checks):
    sys.exit("Some checks FAILED")
