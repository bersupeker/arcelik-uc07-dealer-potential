"""
agent/data_layer.py - the ONLY place the agent gets numbers from (phase 3).

Loads the CSVs and the phase 2 models once and exposes pure Python functions, one per
agent tool. No LLM, no free-form code or SQL: every function takes typed arguments,
validates them against allow-lists, and returns JSON-serialisable dicts that always carry a
"source" object (files / model used, filters applied, rows matched, model version).

Numbers are the same as the dashboard's default view (last 12 months, Nov 2025 – Oct 2026,
all brands and categories): dealer potentials come from data/predictions.csv (cross-fitted,
from a model that never saw that dealer); what-if potentials come from
models/potential_model.joblib (final phase 2 model fitted on all rows).
"""
from __future__ import annotations

import difflib
import json
import math
import os
import sys
import unicodedata
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import common as C  # noqa: E402  (OffsetRegressor must be importable to unpickle the model)

PERIOD = "Nov 2025 – Oct 2026 (last 12 months)"
SORT_FIELDS = {"gap_try", "gap_pct", "target_to_potential", "attainment", "actual_12m"}
DEALER_FILTERS = ("province", "district", "segment", "tier", "dealer_type", "model_flag", "rule_flag")
AGG_METRICS_SALES = {"target_try", "actual_try", "units"}                      # monthly_sales.csv
AGG_METRICS_DEALER = {"model_potential_12m_try", "target_12m_try", "actual_12m_try", "gap_try",
                      "gap_pct", "target_to_potential", "attainment", "phase1_fair_target_12m_try"}
AGG_GROUPS_DEALER = {"province", "segment", "tier", "dealer_type"}
AGG_GROUPS_SALES = AGG_GROUPS_DEALER | {"brand", "category", "month"}
AGG_FUNCS = {"sum", "mean", "median", "count", "min", "max"}
LIMITS = ["Dummy data built for a course assignment - not real Arçelik figures.",
          "Model potential is a benchmark of what a catchment supports at average dealer quality, not a sales forecast.",
          "Dealer quality (execution) is invisible to the model, so actual sales can be far above or below potential.",
          "Catchment data is static; the model must be refit when TÜİK data updates.",
          "Held-out test set is small (24 dealers × 6 months), so metrics are noisy.",
          "No data on competitor prices, salesperson pay, future months (after Oct 2026) or weather forecasts."]

_TR = str.maketrans({"ı": "i", "İ": "i", "I": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
                     "ö": "o", "Ö": "o", "ç": "c", "Ç": "c", "â": "a", "î": "i", "û": "u"})


def norm(s) -> str:
    """Case- and Turkish-character-insensitive key ('Kadıköy' == 'kadikoy' == 'KADIKÖY')."""
    s = str(s).translate(_TR).lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s).split())


def _r(x, nd=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd) if nd else int(round(float(x)))


class DataLayer:
    def __init__(self, root: str = ROOT):
        self.root = root
        rd = lambda f, folder="data": pd.read_csv(os.path.join(root, folder, f), encoding="utf-8-sig")
        self.dealers, self.districts = rd("dealers.csv"), rd("districts.csv")
        self.sales, self.pred = rd("monthly_sales.csv"), rd("predictions.csv")
        self.weather, self.cpi = rd("province_monthly_weather.csv"), rd("price_index.csv")
        self.housing = rd("district_monthly_housing.csv")
        j = lambda f: json.load(open(os.path.join(root, "models", f), encoding="utf-8"))
        self.metrics, self.segments_meta, self.spec = j("metrics.json"), j("segments.json"), j("feature_spec.json")
        self.pot_model = joblib.load(os.path.join(root, "models", "potential_model.joblib"))
        self.seg_model = joblib.load(os.path.join(root, "models", "segment_model.joblib"))
        self.version = self.spec["model_version"]
        self.band = float(self.metrics["band"]["band"])
        self.months = sorted(self.sales.month.unique())
        self._slopes = {}
        self._build_master()

    # ------------------------------------------------------------------ master dealer table (12 months)
    def _build_master(self):
        d = self.dealers.merge(self.districts.drop(columns=["province"]), on="district_id")
        d["sqm_share"] = d.store_sqm / d.groupby("district_id").store_sqm.transform("sum")
        d["households_c"] = d.households * d.sqm_share
        d["rival_stores_per_10k_hh"] = d.rival_stores / d.households * 1e4
        m = d.merge(self.pred, on="dealer_id")
        m["target_to_potential"] = m.target_12m_try / m.model_potential_12m_try
        m["rule_ratio"] = m.target_12m_try / m.phase1_fair_target_12m_try
        m["attainment"] = m.actual_12m_try / m.target_12m_try
        m["actual_to_potential"] = m.actual_12m_try / m.model_potential_12m_try
        m["sales_per_household"] = m.actual_12m_try / m.households_c
        m["peer_index_segment"] = m.sales_per_household / m.groupby("segment_id").sales_per_household.transform("median") * 100
        m["actual_12m"] = m.actual_12m_try
        m["_name"] = m.dealer_name.map(norm)
        self.master = m.set_index("dealer_id", drop=False)
        self.seg_ids = {norm(s): s for s in m.segment_id.unique()}
        self.seg_ids.update({norm(n): i for i, n in zip(m.segment_id, m.segment_name)})

    def _src(self, files, **kw):
        return {"files": files, "model_version": self.version, "period": PERIOD, **kw}

    # ------------------------------------------------------------------ filters
    def _apply_filters(self, df, filters: dict | None):
        applied, errors = {}, []
        for k, v in (filters or {}).items():
            if v in (None, "", []):
                continue
            if k not in DEALER_FILTERS:
                errors.append(f"unknown filter '{k}' (allowed: {', '.join(DEALER_FILTERS)})")
                continue
            if k == "segment":
                sid = self.seg_ids.get(norm(v))
                if not sid:
                    errors.append(f"segment '{v}' not found (segments: {', '.join(sorted(set(self.master.segment_name)))})")
                    continue
                df, applied[k] = df[df.segment_id == sid], sid
                continue
            col = {"district": "district", "province": "province", "tier": "tier", "dealer_type": "dealer_type",
                   "model_flag": "model_flag", "rule_flag": "rule_flag"}[k]
            keep = df[col].map(norm) == norm(v)
            if not keep.any() and not df.empty and not (self.master[col].map(norm) == norm(v)).any():
                errors.append(f"{k} '{v}' is not in the data (values: {', '.join(sorted(self.master[col].astype(str).unique()))})")
                continue
            df, applied[k] = df[keep], v
        return df, applied, errors

    @staticmethod
    def _row(r, band):
        return {"dealer_id": r.dealer_id, "dealer_name": r.dealer_name, "district": r.district, "province": r.province,
                "segment": r.segment_name, "tier": r.tier, "dealer_type": r.dealer_type,
                "target_12m_try": _r(r.target_12m_try), "model_potential_12m_try": _r(r.model_potential_12m_try),
                "actual_12m_try": _r(r.actual_12m_try), "gap_try": _r(r.gap_try), "gap_pct": _r(r.gap_pct, 4),
                "target_to_potential": _r(r.target_to_potential, 3), "attainment": _r(r.attainment, 3),
                "model_flag": r.model_flag, "rule_flag": r.rule_flag}

    # ================================================================== tools
    def rank_dealers(self, sort_by="gap_try", order="desc", limit=10, **filters):
        if sort_by not in SORT_FIELDS:
            return {"error": f"sort_by must be one of {sorted(SORT_FIELDS)}", "source": self._src(["data/predictions.csv"])}
        limit = max(1, min(int(limit or 10), 25))
        df, applied, errors = self._apply_filters(self.master, filters)
        if errors:
            return {"error": "; ".join(errors), "source": self._src(["data/predictions.csv", "data/dealers.csv"], filters=filters)}
        df = df.sort_values(sort_by, ascending=(order == "asc"))
        rows = [self._row(r, self.band) for r in df.head(limit).itertuples()]
        return {"rows": rows, "sorted_by": sort_by, "order": order,
                "source": self._src(["data/predictions.csv", "data/dealers.csv"], filters=applied,
                                    rows_matched=int(len(df)), rows_returned=len(rows),
                                    note=f"model flag band ±{self.band:.0%} (cost-based)")}

    def _find_dealer(self, name_or_id):
        q = norm(name_or_id)
        m, names = self.master, self.master["_name"]
        if q.upper() in m.index:                                   # dealer id, e.g. "d029"
            return "ok", m.loc[[q.upper()]]
        exact = m[names == q]
        if len(exact) == 1:
            return "ok", exact
        toks = q.split()
        part = m[names.map(lambda n: all(t in n for t in toks))] if toks else m.iloc[0:0]
        if len(part) == 1:
            return "ok", part
        if len(part) > 1:
            return "ambiguous", part
        close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.9)
        if len(close) == 1:
            return "ok", m[names == close[0]]
        if close:
            return "ambiguous", m[names.isin(close)]
        return "not_found", m.iloc[0:0]

    def _flag_reasons(self, r):
        b = self.band
        mf = {"over": f"Target is {r.target_to_potential:.2f}× the model potential, above the cost-based band 1 + {b:.2f}.",
              "under": f"Target is {r.target_to_potential:.2f}× the model potential, below the cost-based band 1 − {b:.2f}.",
              "none": f"Target is {r.target_to_potential:.2f}× the model potential, within the ±{b:.0%} band."}[r.model_flag]
        rf = {"over": f"Target is {r.rule_ratio:.2f}× the phase 1 fair target (rule threshold > 1.25).",
              "under": f"Target is {r.rule_ratio:.2f}× the phase 1 fair target (rule threshold < 0.80).",
              "none": f"Target is {r.rule_ratio:.2f}× the phase 1 fair target, within 0.80–1.25."}[r.rule_flag]
        return mf, rf

    def get_dealer(self, name_or_id):
        status, df = self._find_dealer(name_or_id)
        src = self._src(["data/predictions.csv", "data/dealers.csv", "data/districts.csv"], query=name_or_id,
                        rows_matched=int(len(df)))
        if status == "not_found":
            return {"status": "not_found", "message": f"No dealer matching '{name_or_id}' in the dataset (120 dealers).",
                    "source": src}
        if status == "ambiguous":
            return {"status": "ambiguous", "candidates": [{"dealer_id": r.dealer_id, "dealer_name": r.dealer_name,
                                                          "district": r.district, "province": r.province}
                                                         for r in df.head(10).itertuples()], "source": src}
        r = next(df.itertuples())
        mf, rf = self._flag_reasons(r)
        out = self._row(r, self.band)
        out.update({"status": "ok", "phase1_fair_target_12m_try": _r(r.phase1_fair_target_12m_try),
                    "rule_ratio": _r(r.rule_ratio, 3), "actual_to_potential": _r(r.actual_to_potential, 3),
                    "flags_agree": bool(r.flags_agree), "model_flag_reason": mf, "rule_flag_reason": rf,
                    "store_sqm": int(r.store_sqm), "catchment_households": _r(r.households_c),
                    "sales_per_household_try": _r(r.sales_per_household), "peer_index_segment": _r(r.peer_index_segment, 1),
                    "source": src})
        return out

    def compare_to_peers(self, name_or_id):
        g = self.get_dealer(name_or_id)
        if g.get("status") != "ok":
            return g
        r = self.master.loc[g["dealer_id"]]
        peers = self.master[self.master.segment_id == r.segment_id]
        pct = lambda col: _r((peers[col] < r[col]).mean() * 100 + (peers[col] == r[col]).mean() * 50, 1)
        ratio = r.target_to_potential
        verdict = "too high" if ratio > 1 + self.band else "too low" if ratio < 1 - self.band else "fair"
        return {"dealer_id": r.dealer_id, "dealer_name": r.dealer_name, "segment": r.segment_name, "segment_size": int(len(peers)),
                "target_to_potential": _r(ratio, 3), "segment_median_target_to_potential": _r(peers.target_to_potential.median(), 3),
                "percentile_target_to_potential": pct("target_to_potential"),
                "sales_per_household_try": _r(r.sales_per_household), "segment_median_sales_per_household_try": _r(peers.sales_per_household.median()),
                "percentile_sales_per_household": pct("sales_per_household"), "peer_index_segment": _r(r.peer_index_segment, 1),
                "gap_pct": _r(r.gap_pct, 4), "segment_median_gap_pct": _r(peers.gap_pct.median(), 4),
                "verdict": verdict, "verdict_rule": f"fair if target ÷ model potential is within 1 ± {self.band:.2f} (cost-based band from phase 2)",
                "model_flag": r.model_flag, "rule_flag": r.rule_flag,
                "source": self._src(["data/predictions.csv", "models/segments.json", "models/metrics.json (band)"],
                                    peer_group=f"segment {r.segment_id} {r.segment_name}", rows_matched=int(len(peers)))}

    def _district(self, district):
        q = norm(district)
        hit = self.districts[self.districts.district.map(norm) == q]
        if hit.empty:
            close = difflib.get_close_matches(q, list(self.districts.district.map(norm)), n=1, cutoff=0.85)
            if close:
                hit = self.districts[self.districts.district.map(norm) == close[0]]
        return hit

    def district_lookup(self, district):
        hit = self._district(district)
        src = self._src(["data/districts.csv", "data/predictions.csv"], query=district, rows_matched=int(len(hit)))
        if hit.empty:
            return {"status": "not_found", "message": f"District '{district}' is not in the dataset.",
                    "available": {p: sorted(g.district) for p, g in self.districts.groupby("province")}, "source": src}
        x = hit.iloc[0]
        ds = self.master[self.master.district_id == x.district_id]
        return {"status": "ok", "district": x.district, "province": x.province, "region": x.region,
                "population": int(x.population), "households": int(x.households), "avg_household_size": float(x.avg_household_size),
                "income_index": int(x.income_index), "new_housing_units_12m": int(x.new_housing_units_12m),
                "rival_stores": int(x.rival_stores), "rival_stores_per_10k_hh": _r(x.rival_stores / x.households * 1e4, 2),
                "urban_flag": int(x.urban_flag), "segments": sorted(ds.segment_name.unique()),
                "dealers": [self._row(r, self.band) | {"sqm_share": _r(r.sqm_share, 3)} for r in ds.itertuples()],
                "dealers_total_model_potential_12m_try": _r(ds.model_potential_12m_try.sum()),
                "dealers_total_target_12m_try": _r(ds.target_12m_try.sum()), "source": src}

    # ------------------------------------------------------------------ what-if prediction
    def predict_potential(self, district=None, households=None, income_index=None, new_housing_units_12m=None,
                          rival_stores=None, avg_household_size=None, urban_flag=None, months=12, province=None,
                          catchment_share=1.0):
        months = max(1, min(int(months or 12), 24))
        share = float(catchment_share if catchment_share is not None else 1.0)
        if not 0 < share <= 1:
            return {"error": "catchment_share must be in (0, 1]", "source": self._src(["models/potential_model.joblib"])}
        base, overrides = None, {}
        if district:
            hit = self._district(district)
            if hit.empty:
                return {"status": "not_found", "message": f"District '{district}' is not in the dataset - no catchment to predict from.",
                        "source": self._src(["data/districts.csv"], query=district, rows_matched=0)}
            base = hit.iloc[0]
            province = base.province
        given = dict(households=households, income_index=income_index, new_housing_units_12m=new_housing_units_12m,
                     rival_stores=rival_stores, avg_household_size=avg_household_size, urban_flag=urban_flag)
        overrides = {k: v for k, v in given.items() if v is not None}
        if base is None:
            missing = [k for k, v in given.items() if v is None]
            if missing or not province:
                return {"error": "For a what-if catchment without a district give: " + ", ".join(missing + ([] if province else ["province"])),
                        "provinces": sorted(self.districts.province.unique()), "source": self._src(["models/potential_model.joblib"])}
            if norm(province) not in {norm(p) for p in self.districts.province}:
                return {"status": "not_found", "message": f"Province '{province}' is not in the dataset (no climate data).",
                        "source": self._src(["data/province_monthly_weather.csv"])}
            province = next(p for p in self.districts.province.unique() if norm(p) == norm(province))
        cat = {k: (overrides[k] if k in overrides else (base[k] if base is not None else None)) for k in given}
        errors = []
        for k, lo, hi in [("households", 1000, 5e6), ("income_index", 20, 400), ("new_housing_units_12m", 0, 1e6),
                          ("rival_stores", 0, 2000), ("avg_household_size", 1, 8), ("urban_flag", 0, 1)]:
            if not lo <= float(cat[k]) <= hi:
                errors.append(f"{k}={cat[k]} is not a plausible value ({lo}–{hi})")
        if errors:
            return {"error": "; ".join(errors), "source": self._src(["models/feature_spec.json"])}

        bid = base.district_id if base is not None else None
        scen = self._predict(cat, province, months, share, base if (base is not None and "new_housing_units_12m" not in overrides) else None, bid)
        out = {"status": "ok", "province": province, "district": base.district if base is not None else None,
               "inputs": {k: (float(v) if k != "urban_flag" else int(v)) for k, v in cat.items()} | {"catchment_share": share},
               "potential_try": _r(scen["total"]), "by_category_try": {k: _r(v) for k, v in scen["by_cat"].items()},
               "months": months, "window": f"{self.months[-months]} … {self.months[-1]}",
               "segment": scen["segment"], "warnings": scen["warnings"], "reliable": not scen["warnings"],
               "benchmark_note": "Model potential = what this catchment supports at average dealer quality; not a forecast."}
        if base is not None and overrides:
            b = self._predict({k: base[k] for k in given}, province, months, share, base, bid)
            eff = self._average_effect(base, overrides, share, bid)
            new = b["total"] * math.exp(eff)
            out["baseline_potential_try"] = _r(b["total"])
            out["potential_try"] = _r(new)
            out["change_try"] = _r(new - b["total"])
            out["change_pct"] = _r(math.exp(eff) - 1, 4)
            out["point_model_potential_try"] = _r(scen["total"])
            out["point_model_change_pct"] = _r(scen["total"] / b["total"] - 1, 4)
            out["what_if_method"] = ("scenario = district baseline × exp(Σ model sensitivity × change): each sensitivity is the "
                                     "slope of the model's partial-dependence curve over the training range (1,500 reference rows, "
                                     "model that never saw this district). The single-point re-run is shown as point_model_* - tree "
                                     "models move in steps, so a point re-run can show 0% or a jump for small changes.")
            out["changed_inputs"] = {k: {"from": float(base[k]), "to": float(v)} for k, v in overrides.items()}
            out["warnings"] = sorted(set(out["warnings"] + b["warnings"]))
            out["reliable"] = not out["warnings"]
        out["source"] = self._src(["models/potential_model.joblib", "models/feature_spec.json", "models/segment_model.joblib",
                                   "data/province_monthly_weather.csv", "data/price_index.csv"]
                                  + (["data/districts.csv", "data/district_monthly_housing.csv"] if base is not None else []),
                                  model=self.spec["model"] + (" · district-cross-fitted (never saw this district)" if base is not None
                                                              else " · mean of 5 district-cross-fitted models"),
                                  rows_predicted=months * len(C.CATS),
                                  assumptions="whole-district catchment unless catchment_share < 1; nominal TRY at the window's CPI"
                                  + ("" if base is not None and "new_housing_units_12m" not in overrides
                                     else "; monthly new housing assumed steady (12-month total ÷ 12)"))
        return out

    def _slope(self, model_key, feature):
        """Average sensitivity of the model to one input: least-squares slope of its partial-dependence curve
        (mean log prediction over the reference rows) across the training range p01..p99. Cached."""
        key = (model_key, feature)
        if key in self._slopes:
            return self._slopes[key]
        pm = self.pot_model
        pred = (lambda X: pm["fold_models"][model_key].predict(X)) if model_key is not None else \
               (lambda X: np.mean([m_.predict(X) for m_ in pm["fold_models"]], axis=0))
        sp = self.spec["features"]["new_housing_12m_per_1000hh" if feature == "housing" else feature]
        grid = np.linspace(sp["p01"], sp["p99"], 15)
        ys = []
        for v in grid:
            X = pm["pd_ref"].copy()
            if feature == "housing":                     # more new homes moves both housing features together
                X["new_housing_12m_per_1000hh"], X["new_housing_lag1_3_per_1000hh"] = v, v / 12
            else:
                X[feature] = v
            ys.append(float(pred(X).mean()))
        slope = float(np.polyfit(grid, ys, 1)[0])
        self._slopes[key] = slope
        return slope

    def _average_effect(self, base, overrides, share, district_id):
        """Log-point change = Σ slope(feature) × Δfeature for the changed inputs, using the model that never saw
        this district. Linear sensitivities avoid the step artefacts of re-running a single point through trees."""
        pm = self.pot_model
        mk = pm["district_fold"].get(district_id)
        h0, h1 = float(base.households), float(overrides.get("households", base.households))
        v = lambda k: float(overrides.get(k, base[k]))
        eff = 0.0
        if "households" in overrides:
            eff += self._slope(mk, "log_households_c") * (math.log(h1 * share) - math.log(h0 * share))
        if "income_index" in overrides:
            eff += self._slope(mk, "income_index") * (v("income_index") - float(base.income_index))
        if "rival_stores" in overrides or "households" in overrides:
            eff += self._slope(mk, "rival_stores_per_10k_hh") * (v("rival_stores") / h1 * 1e4 - float(base.rival_stores) / h0 * 1e4)
        if "new_housing_units_12m" in overrides or "households" in overrides:
            eff += self._slope(mk, "housing") * (v("new_housing_units_12m") / h1 * 1000 - float(base.new_housing_units_12m) / h0 * 1000)
        if "avg_household_size" in overrides:
            eff += self._slope(mk, "avg_household_size") * (v("avg_household_size") - float(base.avg_household_size))
        if "urban_flag" in overrides:
            eff += self._slope(mk, "urban_flag") * (v("urban_flag") - float(base.urban_flag))
        return eff

    def _predict(self, cat, province, months, share, base_for_housing, base_district_id=None):
        hh_c = float(cat["households"]) * share
        win = self.months[-months:]
        temps = self.weather[self.weather.province == province].set_index("month").avg_temp_c
        cpi = self.cpi.set_index("month").cpi_index
        if base_for_housing is not None:   # existing district: real monthly housing lags, as in training
            h = self.housing[self.housing.district_id == base_for_housing.district_id].set_index("month").new_housing_units.sort_index()
            hm = list(h.index)
            nh12 = {m: h.iloc[hm.index(m) - 12:hm.index(m)].sum() for m in win}
            lag = {m: h.iloc[hm.index(m) - 3:hm.index(m)].mean() for m in win}
        else:
            nh12 = {m: float(cat["new_housing_units_12m"]) for m in win}
            lag = {m: float(cat["new_housing_units_12m"]) / 12 for m in win}
        hh_d = float(cat["households"])
        rows = []
        for m in win:
            for c in C.CATS:
                rows.append({"log_households_c": math.log(hh_c), "income_index": float(cat["income_index"]),
                             "new_housing_12m_per_1000hh": nh12[m] / hh_d * 1000,
                             "new_housing_lag1_3_per_1000hh": lag[m] / hh_d * 1000,
                             "rival_stores_per_10k_hh": float(cat["rival_stores"]) / hh_d * 1e4,
                             "avg_household_size": float(cat["avg_household_size"]), "urban_flag": int(cat["urban_flag"]),
                             "avg_temp_c": float(temps[m]), "month_of_year": int(m[5:7]), "category": c, "_m": m})
        X = pd.DataFrame(rows)
        pm = self.pot_model
        if base_district_id and base_district_id in pm["district_fold"]:
            logp = pm["fold_models"][pm["district_fold"][base_district_id]].predict(X[C.FEATURES])   # never saw this district
        else:
            logp = np.mean([m_.predict(X[C.FEATURES]) for m_ in pm["fold_models"]], axis=0)        # new catchment
        pred = np.expm1(logp) * pm["smearing_factor"]
        X["try"] = pred * X._m.map(cpi).values / 100
        warnings = []
        for f, s in self.spec["features"].items():
            if s.get("type") == "categorical":
                continue
            lo, hi = X[f].min(), X[f].max()
            if lo < s["min"] or hi > s["max"]:
                v = lo if lo < s["min"] else hi
                warnings.append(f"extrapolation: {f} = {v:.2f} is outside the training range {s['min']:.2f}–{s['max']:.2f}; "
                                f"treat the number as indicative only")
        f6 = pd.DataFrame([{"log_households_c": math.log(hh_c), "income_index": float(cat["income_index"]),
                            "new_housing_per_1000hh": float(np.mean(list(nh12.values()))) / hh_d * 1000,
                            "rival_stores_per_10k_hh": float(cat["rival_stores"]) / hh_d * 1e4,
                            "avg_household_size": float(cat["avg_household_size"]), "urban_flag": int(cat["urban_flag"])}])
        sm = self.seg_model
        cl = int(sm["kmeans"].predict(sm["scaler"].transform(f6[sm["features"]]))[0])
        sid = sm["cluster_to_segment"][cl]
        return {"total": float(X["try"].sum()), "by_cat": X.groupby("category")["try"].sum().to_dict(),
                "segment": {"segment_id": sid, "segment_name": sm["segment_names"][sid]}, "warnings": warnings}

    # ------------------------------------------------------------------ segments / model / aggregates
    def segment_summary(self, segment=None):
        segs = []
        for s in self.segments_meta["segments"]:
            g = self.master[self.master.segment_id == s["segment_id"]]
            segs.append({"segment_id": s["segment_id"], "segment_name": s["segment_name"], "dealers": int(len(g)),
                         "households": _r(g.households_c.sum()), "actual_12m_try": _r(g.actual_12m_try.sum()),
                         "model_potential_12m_try": _r(g.model_potential_12m_try.sum()), "target_12m_try": _r(g.target_12m_try.sum()),
                         "median_gap_pct": _r(g.gap_pct.median(), 4), "share_flagged_model": _r((g.model_flag != "none").mean(), 4),
                         "share_over_targeted_model": _r((g.model_flag == "over").mean(), 4),
                         "share_under_targeted_model": _r((g.model_flag == "under").mean(), 4),
                         "recommended_action": s["action"], "profile": {k: _r(v, 2) for k, v in s["profile"].items()}})
        src = self._src(["models/segments.json", "data/predictions.csv"], k=self.segments_meta["k"])
        if segment:
            sid = self.seg_ids.get(norm(segment))
            if not sid:
                return {"status": "not_found", "message": f"Segment '{segment}' not found.",
                        "segments": [s["segment_name"] for s in segs], "source": src}
            segs = [s for s in segs if s["segment_id"] == sid]
        return {"segments": segs, "source": src | {"rows_matched": len(segs)}}

    def model_info(self):
        t = self.metrics["test"]
        keep = ("row_MAE_log", "row_R2_log", "WAPE", "MAE_TRY", "R2", "within_15pct")
        return {"what_it_predicts": "Model potential: sales a dealer's catchment supports at average dealer quality (benchmark, not forecast).",
                "model": self.metrics["selection"]["chosen"], "model_version": self.version,
                "held_out_test": {k: {m: _r(v[m], 4) for m in keep} for k, v in t.items()},
                "test_set": f"{self.metrics['split']['test_dealers']} unseen dealers × {self.metrics['split']['test_months'][0]} … {self.metrics['split']['test_months'][1]}",
                "model_beats_baselines": self.metrics["model_beats_baselines"],
                "top_drivers": [{"feature": r["feature"], "importance": _r(r["importance"], 4)} for r in self.metrics["importance"][:5]],
                "flag_band": self.band, "flag_costs_try": self.metrics["band"]["costs_try"],
                "segments_k": self.segments_meta["k"], "limits": LIMITS,
                "data_coverage": {"months": f"{self.months[0]} … {self.months[-1]}", "provinces": sorted(self.districts.province.unique()),
                                  "districts": int(len(self.districts)), "dealers": int(len(self.dealers)),
                                  "brands": sorted(self.sales.brand.unique()), "categories": sorted(self.sales.category.unique())},
                "source": {"files": ["models/metrics.json", "models/segments.json", "models/feature_spec.json"],
                           "model_version": self.version, "trained_at": self.spec["trained_at"]}}

    def aggregate(self, metric, agg="sum", group_by=None, filters=None, month_from=None, month_to=None, brand=None, category=None):
        filters = dict(filters or {})
        if agg not in AGG_FUNCS:
            return {"error": f"agg must be one of {sorted(AGG_FUNCS)}"}
        if metric in AGG_METRICS_SALES:
            allowed_groups, files = AGG_GROUPS_SALES, ["data/monthly_sales.csv", "data/dealers.csv", "data/predictions.csv"]
        elif metric in AGG_METRICS_DEALER:
            allowed_groups, files = AGG_GROUPS_DEALER, ["data/predictions.csv", "data/dealers.csv"]
            if brand or category or month_from or month_to:
                return {"error": f"{metric} is a dealer-level 12-month figure; brand/category/month filters only work with "
                                 f"{sorted(AGG_METRICS_SALES)}"}
        else:
            return {"error": f"metric must be one of {sorted(AGG_METRICS_SALES | AGG_METRICS_DEALER)}"}
        if group_by and group_by not in allowed_groups:
            return {"error": f"group_by '{group_by}' not allowed for {metric} (allowed: {sorted(allowed_groups)})"}
        dl, applied, errors = self._apply_filters(self.master, filters)
        if errors:
            return {"error": "; ".join(errors)}
        if metric in AGG_METRICS_SALES:
            s = self.sales[self.sales.dealer_id.isin(dl.dealer_id)]
            for col, v in (("brand", brand), ("category", category)):
                if v:
                    vals = {norm(x): x for x in s[col].unique()}
                    if norm(v) not in vals:
                        return {"error": f"{col} '{v}' is not in the data (values: {sorted(self.sales[col].unique())})"}
                    s = s[s[col] == vals[norm(v)]]
                    applied[col] = vals[norm(v)]
            for bound, op in ((month_from, "ge"), (month_to, "le")):
                if bound:
                    if bound > self.months[-1] or bound < self.months[0]:
                        return {"status": "out_of_range", "message": f"Month {bound} is outside the data ({self.months[0]} … {self.months[-1]}); "
                                                                     "the data has no future months."}
                    s = s[getattr(s.month, op)(bound)]
            applied["months"] = f"{month_from or self.months[0]} … {month_to or self.months[-1]}"
            s = s.merge(dl[["dealer_id", "province", "segment_name", "tier", "dealer_type"]].reset_index(drop=True), on="dealer_id")
            df, gcol = s, {"segment": "segment_name"}.get(group_by, group_by)
        else:
            df, gcol = dl, {"segment": "segment_name"}.get(group_by, group_by)
            applied["months"] = PERIOD
        fn = {"count": "count"}.get(agg, agg)
        if gcol:
            res = df.groupby(gcol)[metric].agg(fn)
            values = [{"group": str(k), "value": _r(v, 4)} for k, v in res.items()]
        else:
            values = [{"group": "all", "value": _r(getattr(df[metric], fn)(), 4)}]
        return {"metric": metric, "agg": agg, "group_by": group_by, "values": values,
                "source": {"files": files, "filters": applied, "rows_matched": int(len(df)), "model_version": self.version}}


@lru_cache(maxsize=1)
def get_data_layer() -> DataLayer:
    return DataLayer()
