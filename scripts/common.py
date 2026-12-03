"""
common.py - shared data access for phase 2 (split.py, train_model.py, segment.py).

The modelling table has one row per dealer × month × category (brands summed).
Target variable: y = log1p(real sales), real sales = actual_try / cpi_index × 100
(constant Nov-2024 prices).

Access control (rule 2: the test set is used ONCE):
  load_panel("train")  -> only training rows (training dealers, first 18 months)
  load_panel("test")   -> only allowed inside evaluate_once(); writes the lock file first
  load_panel("all")    -> only allowed AFTER the lock exists (dashboard cross-fitting)
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
SPLIT = os.path.join(DATA, "split.json")
LOCK = os.path.join(MODELS, "test_evaluated.lock")
os.makedirs(MODELS, exist_ok=True)

SEED = 20241101
CATS = ["Refrigerator", "Washing machine", "Dishwasher", "Oven/Cooker", "TV", "Air conditioner", "Small appliances"]

# features: catchment + calendar only
NUMERIC = ["log_households_c", "income_index", "new_housing_12m_per_1000hh", "new_housing_lag1_3_per_1000hh",
           "rival_stores_per_10k_hh", "avg_household_size", "urban_flag", "avg_temp_c", "month_of_year"]
CATEGORICAL = ["category"]
FEATURES = NUMERIC + CATEGORICAL

# columns that must never be features (rule 3 + "potential must not copy the target")
FORBIDDEN = {
    "dealer_id": "identifier - would let the model memorise dealers",
    "dealer_name": "identifier",
    "target_try": "set by sales management; potential would copy the target",
    "units": "known only after the sale (outcome)",
    "actual_try": "the outcome itself",
    "attainment": "derived from actual sales (outcome)",
    "peer_index": "derived from actual sales (outcome)",
    "sales_per_household": "derived from actual sales (outcome)",
    "phase1_flags": "derived from actual sales and targets",
    "phase1_potential_index": "hand-set heuristic we want to replace; would leak the old answer",
    "phase1_fair_target": "derived from targets",
    "tier": "store size class - a dealer decision, not catchment; proxies dealer identity",
    "store_sqm": "used only to split the district catchment, not as a feature",
    "sales_rep": "organisational, not catchment",
    "dealer_type": "dealer decision, not catchment",
    "opening_year": "dealer attribute, not catchment",
    "brand": "potential is modelled for both brands together",
}


def read(name):
    return pd.read_csv(os.path.join(DATA, name), encoding="utf-8-sig")


def dealer_catchment():
    """One row per dealer with catchment indicators (store_sqm share of the district)."""
    dealers, districts = read("dealers.csv"), read("districts.csv")
    dd = dealers.merge(districts.drop(columns=["province"]), on="district_id")
    dd["sqm_share"] = dd.store_sqm / dd.groupby("district_id").store_sqm.transform("sum")
    dd["households_c"] = dd.households * dd.sqm_share
    dd["population_c"] = dd.population * dd.sqm_share
    dd["new_housing_12m_c"] = dd.new_housing_units_12m * dd.sqm_share
    dd["rival_stores_per_10k_hh"] = dd.rival_stores / dd.households * 10000
    return dd


def build_panel():
    """All dealer × month × category rows with features and target. Internal - use load_panel()."""
    dd = dealer_catchment()
    sales = read("monthly_sales.csv")
    cpi = read("price_index.csv").set_index("month").cpi_index
    weather = read("province_monthly_weather.csv")
    housing = read("district_monthly_housing.csv")
    months = sorted(sales.month.unique())

    s = sales.groupby(["dealer_id", "month", "category"], as_index=False)[["actual_try"]].sum()
    s["real_sales"] = s.actual_try / s.month.map(cpi) * 100
    s["y"] = np.log1p(s.real_sales)
    s["month_idx"] = s.month.map({m: i for i, m in enumerate(months)})
    s["month_of_year"] = s.month.str[5:7].astype(int)

    # housing features known BEFORE the month: trailing 12 months and average of months m-1..m-3
    h = housing.pivot(index="district_id", columns="month", values="new_housing_units")
    hcols = list(h.columns)
    feats = []
    for m in months:
        k = hcols.index(m)
        feats.append(pd.DataFrame({"district_id": h.index, "month": m,
                                   "nh12": h.iloc[:, k - 12:k].sum(axis=1).values,
                                   "nh_lag": h.iloc[:, k - 3:k].mean(axis=1).values}))
    hf = pd.concat(feats)
    p = s.merge(dd[["dealer_id", "district_id", "province", "region", "sqm_share", "households_c", "income_index",
                    "rival_stores_per_10k_hh", "avg_household_size", "urban_flag"]], on="dealer_id")
    p = p.merge(hf, on=["district_id", "month"]).merge(weather, on=["province", "month"])
    p["log_households_c"] = np.log(p.households_c)
    p["new_housing_12m_per_1000hh"] = p.nh12 * p.sqm_share / p.households_c * 1000
    p["new_housing_lag1_3_per_1000hh"] = p.nh_lag * p.sqm_share / p.households_c * 1000
    p["cpi_index"] = p.month.map(cpi)
    p = p.drop(columns=["nh12", "nh_lag"]).sort_values(["dealer_id", "month", "category"]).reset_index(drop=True)
    assert not set(FEATURES) & set(FORBIDDEN), "a forbidden column is among the features"
    return p


def load_split():
    with open(SPLIT, encoding="utf-8") as fh:
        return json.load(fh)


def _masks(p, sp):
    test_d, train_d = set(sp["test_dealers"]), set(sp["train_dealers"])
    tr = p.dealer_id.isin(train_d) & p.month_idx.isin(sp["train_month_idx"])
    te = p.dealer_id.isin(test_d) & p.month_idx.isin(sp["test_month_idx"])
    return tr, te


def load_panel(part, _evaluation_token=None):
    p, sp = build_panel(), load_split()
    tr, te = _masks(p, sp)
    if part == "train":
        out = p[tr].reset_index(drop=True)
        assert not out.dealer_id.isin(sp["test_dealers"]).any(), "test dealer leaked into training"
        assert out.month_idx.max() < min(sp["test_month_idx"]), "test month leaked into training"
        return out
    if part == "test":
        if _evaluation_token != "evaluate_once":
            raise PermissionError("Test rows can only be read by evaluate_once().")
        return p[te].reset_index(drop=True)
    if part == "all":
        if not os.path.exists(LOCK):
            raise PermissionError("All rows (incl. test) are only available after the one test evaluation.")
        return p
    raise ValueError(part)


def evaluate_once():
    """Write the lock, then return the test rows. Refuses a second evaluation."""
    if os.path.exists(LOCK):
        raise PermissionError("Test set already evaluated (lock file exists). Re-run split.py to start a new experiment.")
    test = load_panel("test", _evaluation_token="evaluate_once")
    with open(LOCK, "w", encoding="utf-8") as fh:
        json.dump({"evaluated_at": datetime.now().isoformat(timespec="seconds"), "n_rows": len(test),
                   "n_dealers": int(test.dealer_id.nunique()), "evaluations": 1}, fh)
    return test


class OffsetRegressor:
    """Wraps a regressor so it learns log sales PER HOUSEHOLD (exposure offset), then adds
    log households back. The target is still log1p(real sales); this lets tree models scale to
    catchments larger than any seen in training instead of capping at the biggest leaf."""

    def __init__(self, base, offset_col="log_households_c"):
        self.base, self.offset_col = base, offset_col

    def fit(self, X, y):
        self.base.fit(X, np.asarray(y) - X[self.offset_col].values)
        return self

    def predict(self, X):
        return self.base.predict(X) + X[self.offset_col].values

    def get_params(self, deep=True):
        return {"base": self.base, "offset_col": self.offset_col}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self
