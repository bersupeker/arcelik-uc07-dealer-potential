"""
segment.py - unsupervised peer groups from catchment only (phase 2).

Features per dealer (standardised): log catchment households, income_index,
new housing per 1,000 households, rival stores per 10k households, avg household size,
urban_flag. No sales, no targets.
KMeans for k = 2…10 (n_init = 20, fixed seed) -> elbow (inertia) + silhouette.
k is chosen from 4–6 (business range: small enough to act on, big enough to compare)
by the best silhouette, cross-checked with the elbow.

Outputs: models/segments.json (profiles, actions, curves, residuals by segment),
data/predictions.csv (segment_id, segment_name filled in), models/segments_eval.json
(adjusted Rand index vs the generator's hidden archetypes - docs only, not dashboard).

Run after train_model.py:  python scripts/segment.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# Workaround for a known bug in old threadpoolctl versions (crash inside KMeans' BLAS check on
# some macOS / Anaconda setups). Only applied when the bug is present; results are unaffected.
try:
    import threadpoolctl
    threadpoolctl.threadpool_info()
except Exception:
    import sklearn.cluster._kmeans as _km
    import sklearn.utils.fixes as _fx
    import contextlib
    _fx.threadpool_info = lambda: []
    _km.threadpool_info = lambda: []
    _km.threadpool_limits = lambda *a, **k: contextlib.nullcontext()

K_RANGE = range(2, 11)
BUSINESS_K = (4, 5, 6)
FEATS = ["log_households_c", "income_index", "new_housing_per_1000hh", "rival_stores_per_10k_hh",
         "avg_household_size", "urban_flag"]
ACTIONS = {
    "Affluent urban core": "Shift targets toward premium mix (built-in dishwashers, AC, large TVs) instead of volume stretch.",
    "Growing suburbs": "Raise targets in line with the housing pipeline; push built-in kitchen bundles with developers.",
    "Crowded competitive centres": "Hold volume targets; fund local price-match and service promotions to defend share.",
    "Large-family heartland": "Lead with large-capacity washers / fridges and instalment financing; set targets per household.",
    "Small-town low density": "Lower volume targets toward potential; reward coverage (delivery radius, service visits).",
    "Mixed urban": "Keep targets at model potential; review dealer by dealer.",
}

dd = C.dealer_catchment()
dd["log_households_c"] = np.log(dd.households_c)
dd["new_housing_per_1000hh"] = dd.new_housing_12m_c / dd.households_c * 1000
SCALER = StandardScaler().fit(dd[FEATS])
X = SCALER.transform(dd[FEATS])

curve = []
models = {}
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=C.SEED).fit(X)
    models[k] = km
    curve.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(silhouette_score(X, km.labels_))})
cv = pd.DataFrame(curve)
# elbow: point of the inertia curve furthest from the straight line between k=2 and k=10
x0, y0, x1, y1 = cv.k.iloc[0], cv.inertia.iloc[0], cv.k.iloc[-1], cv.inertia.iloc[-1]
dist = np.abs((y1 - y0) * cv.k - (x1 - x0) * cv.inertia + x1 * y0 - y1 * x0) / np.hypot(y1 - y0, x1 - x0)
elbow_k = int(cv.k[dist.idxmax()])
best_sil_k = int(cv.k[cv.silhouette.idxmax()])
SIL_TIE = 0.01   # silhouettes this close are treated as a tie -> business sense / elbow decides
sil = cv.set_index("k").silhouette
in_range = sil[list(BUSINESS_K)]
near = in_range[in_range >= in_range.max() - SIL_TIE]
K = elbow_k if elbow_k in near.index else int(in_range.idxmax())
reason = (f"Inside the business range 4–6 the silhouette is highest at k={int(in_range.idxmax())} ({in_range.max():.3f}); "
          + (f"k={K} is within {SIL_TIE} of it ({sil[K]:.3f}) and is where the inertia curve bends (elbow), "
             if K != int(in_range.idxmax()) else f"the elbow of the inertia curve is at k={elbow_k}. ")
          + f"k={K} keeps segments small enough to act on and big enough (≥{{min_n}} dealers) to compare dealers fairly"
          + (", and it separates crowded competitive centres from affluent cores, which need different actions."
             if K == 5 else "."))
labels = models[K].labels_
dd["cluster"] = labels

# ---- name segments from their profiles
prof = dd.groupby("cluster")[FEATS + ["households_c"]].mean()
prof["urban_share"] = dd.groupby("cluster").urban_flag.mean()
names, left = {}, set(prof.index)


def take(name, series, mode="max", cond=None):
    cand = series[list(left)]
    if cond is not None:
        cand = cand[cond[list(left)]]
    if cand.empty:
        return
    c = cand.idxmax() if mode == "max" else cand.idxmin()
    names[c] = name
    left.discard(c)


take("Small-town low density", prof.urban_share, "min", cond=prof.urban_share < 0.5)
take("Affluent urban core", prof.income_index)
take("Growing suburbs", prof.new_housing_per_1000hh)
take("Large-family heartland", prof.avg_household_size)
take("Crowded competitive centres", prof.rival_stores_per_10k_hh)
for i, c in enumerate(sorted(left)):
    names[c] = "Mixed urban" + (f" {i + 1}" if len(left) > 1 else "")
order = ["Affluent urban core", "Growing suburbs", "Crowded competitive centres", "Large-family heartland",
         "Small-town low density"]
ranked = sorted(names, key=lambda c: order.index(names[c]) if names[c] in order else 99)
seg_id = {c: f"S{i + 1}" for i, c in enumerate(ranked)}
dd["segment_id"] = dd.cluster.map(seg_id)
# phase 3: save the clustering so a what-if catchment can be assigned to a segment
import joblib  # noqa: E402
joblib.dump({"kmeans": models[K], "scaler": SCALER, "features": FEATS, "cluster_to_segment": seg_id,
             "segment_names": {seg_id[c]: names[c] for c in names}, "k": K},
            os.path.join(C.MODELS, "segment_model.joblib"))
dd["segment_name"] = dd.cluster.map(names)

# ---- fill predictions.csv and compute segment table
pred = pd.read_csv(os.path.join(C.DATA, "predictions.csv"), encoding="utf-8-sig")
seg = dd.set_index("dealer_id")[["segment_id", "segment_name"]]
pred["segment_id"] = pred.dealer_id.map(seg.segment_id)
pred["segment_name"] = pred.dealer_id.map(seg.segment_name)
pred.to_csv(os.path.join(C.DATA, "predictions.csv"), index=False, encoding="utf-8-sig")

p = pred.set_index("dealer_id").join(dd.set_index("dealer_id")[["households_c"] + FEATS])
p["sphh"] = p.actual_12m_try / p.households_c
p["peer_index_segment"] = p.sphh / p.groupby("segment_id").sphh.transform("median") * 100
segments = []
for sid, g in p.groupby("segment_id"):
    nm = g.segment_name.iloc[0]
    segments.append({
        "segment_id": sid, "segment_name": nm, "dealers": int(len(g)), "households": float(g.households_c.sum()),
        "actual_12m_try": float(g.actual_12m_try.sum()), "model_potential_12m_try": float(g.model_potential_12m_try.sum()),
        "target_12m_try": float(g.target_12m_try.sum()), "median_gap_pct": float(g.gap_pct.median()),
        "share_flagged_model": float((g.model_flag != "none").mean()),
        "profile": {f: float(g[f].mean()) for f in FEATS},
        "action": ACTIONS.get(nm.rstrip(" 0123456789"), ACTIONS["Mixed urban"])})
reason = reason.replace("{min_n}", str(min(s["dealers"] for s in segments)))

# residuals of the held-out test by segment (from saved test predictions; no re-evaluation)
tp = pd.read_csv(os.path.join(C.MODELS, "test_predictions.csv"), encoding="utf-8-sig")
tp["segment_name"] = tp.dealer_id.map(seg.segment_name)
rs = tp.groupby("segment_name").agg(actual=("actual_try", "sum"), pred=("pred_real_try", "sum"),
                                    mae_log=("resid_log", lambda s: s.abs().mean()), n_dealers=("dealer_id", "nunique"))
rs["bias_pct"] = rs.actual / rs.pred - 1
test_err = [{"key": k, **{c: float(v) for c, v in r.items()}} for k, r in rs.iterrows()]

out = {"k": K, "elbow_k": elbow_k, "best_silhouette_k": best_sil_k, "reason": reason, "features": FEATS,
       "curve": curve, "segments": segments, "test_errors_by_segment": test_err,
       "peer_index_segment": p.peer_index_segment.round(1).to_dict()}
with open(os.path.join(C.MODELS, "segments.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, ensure_ascii=False)

# ---- docs-only: how well do clusters match the hidden archetypes?
truth = pd.read_csv(os.path.join(C.ROOT, "truth", "hidden_truth.csv"), encoding="utf-8-sig").set_index("dealer_id")
arch = truth.archetype_name.reindex(dd.dealer_id).values
ari = float(adjusted_rand_score(arch, dd.segment_name))
ct = pd.crosstab(dd.segment_name.values, arch)
with open(os.path.join(C.MODELS, "segments_eval.json"), "w", encoding="utf-8") as fh:
    json.dump({"adjusted_rand_index": ari, "k": K, "crosstab": {r: ct.loc[r].to_dict() for r in ct.index}}, fh,
              indent=2, ensure_ascii=False)

print(cv.round(3).to_string(index=False))
print(f"\nchosen k = {K}  (elbow {elbow_k}, best silhouette {best_sil_k})")
for s in segments:
    print(f"  {s['segment_id']} {s['segment_name']:<28} {s['dealers']:>3} dealers  median gap {s['median_gap_pct']:+.1%}  "
          f"flagged {s['share_flagged_model']:.0%}")
print(f"\nAdjusted Rand index vs hidden archetypes: {ari:.3f}")
print(ct.to_string())
