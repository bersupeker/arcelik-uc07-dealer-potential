"""Unit tests for agent/data_layer.py - pure functions, no LLM."""
import json
import os
import re

import pandas as pd
import pytest

from agent.data_layer import DataLayer, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def dl():
    return DataLayer(ROOT)


@pytest.fixture(scope="session")
def pred():
    p = pd.read_csv(os.path.join(ROOT, "data", "predictions.csv"), encoding="utf-8-sig")
    d = pd.read_csv(os.path.join(ROOT, "data", "dealers.csv"), encoding="utf-8-sig")
    return p.merge(d, on="dealer_id")


def test_norm_turkish():
    assert norm("KADIKÖY") == norm("kadıköy") == "kadikoy"
    assert norm("Yıldız  Elektronik!") == "yildiz elektronik"


def test_every_tool_has_source(dl):
    outs = [dl.rank_dealers("gap_try"), dl.get_dealer("D029"), dl.compare_to_peers("D029"), dl.district_lookup("Kadıköy"),
            dl.predict_potential(district="Kadıköy"), dl.segment_summary(), dl.model_info(), dl.aggregate("actual_try")]
    for o in outs:
        assert "source" in o and "model_version" in o["source"], o


def test_rank_matches_predictions(dl, pred):
    out = dl.rank_dealers("gap_try", "desc", 5)
    exp = pred.sort_values("gap_try", ascending=False).head(5)
    assert [r["dealer_name"] for r in out["rows"]] == list(exp.dealer_name)
    assert [r["gap_try"] for r in out["rows"]] == [int(round(x)) for x in exp.gap_try]
    assert out["source"]["rows_matched"] == 120


def test_rank_filters_and_limit(dl, pred):
    out = dl.rank_dealers("gap_pct", "asc", 3, province="ankara", model_flag="under")
    exp = pred[(pred.province == "Ankara") & (pred.model_flag == "under")].sort_values("gap_pct").head(3)
    assert [r["dealer_id"] for r in out["rows"]] == list(exp.dealer_id)
    assert len(dl.rank_dealers("attainment", limit=500)["rows"]) == 25
    assert "error" in dl.rank_dealers("gap_try", colour="red")
    assert "error" in dl.rank_dealers("profit")
    assert "error" in dl.rank_dealers("gap_try", province="Trabzon")


def test_get_dealer_fuzzy(dl):
    assert dl.get_dealer("yildiz elektronik")["dealer_id"] == "D051"
    assert dl.get_dealer("d029")["dealer_name"] == "EMPEROR Sarp Sergin Ünal"
    amb = dl.get_dealer("Yıldız")
    assert amb["status"] == "ambiguous" and len(amb["candidates"]) >= 5
    assert dl.get_dealer("Mavi Elektrik")["status"] == "not_found"


def test_get_dealer_profile(dl, pred):
    g = dl.get_dealer("EMPEROR Sarp Sergin Ünal")
    r = pred[pred.dealer_id == "D029"].iloc[0]
    assert g["target_12m_try"] == int(r.target_12m_try) and g["model_potential_12m_try"] == int(round(r.model_potential_12m_try))
    assert g["model_flag"] == "none" and "within" in g["model_flag_reason"]


def test_compare_verdict_uses_band(dl):
    band = json.load(open(os.path.join(ROOT, "models", "metrics.json")))["band"]["band"]
    for d in ("D051", "D029", "D054"):
        c = dl.compare_to_peers(d)
        r = c["target_to_potential"]
        exp = "too high" if r > 1 + band else "too low" if r < 1 - band else "fair"
        assert c["verdict"] == exp


def test_district(dl):
    k = dl.district_lookup("KADIKOY")
    assert k["status"] == "ok" and any(x["dealer_name"].startswith("EMPEROR") for x in k["dealers"])
    assert dl.district_lookup("Beyoğlu")["status"] == "not_found"


def test_predict_potential(dl):
    base = dl.predict_potential(district="Kadıköy")
    rs = dl.district_lookup("Kadıköy")["rival_stores"]
    wi = dl.predict_potential(district="Kadıköy", rival_stores=rs + 3)
    assert base["potential_try"] > 0 and wi["baseline_potential_try"] == base["potential_try"]
    assert wi["potential_try"] < base["potential_try"] and wi["change_pct"] < 0          # more rivals -> less potential
    assert dl.predict_potential(district="Kadıköy") == base                              # deterministic
    far = dl.predict_potential(district="Kadıköy", rival_stores=900)
    assert far["reliable"] is False and any("extrapolation" in w for w in far["warnings"])
    assert "error" in dl.predict_potential(households=50000, income_index=120)            # incomplete what-if
    assert "error" in dl.predict_potential(district="Kadıköy", income_index=-5)
    assert dl.predict_potential(district="Atlantis")["status"] == "not_found"
    half = dl.predict_potential(district="Kadıköy", catchment_share=0.5)
    assert half["potential_try"] < base["potential_try"]


def test_segments_and_model_info(dl, pred):
    s = dl.segment_summary()["segments"]
    assert len(s) == 5 and sum(x["dealers"] for x in s) == 120
    over = max(s, key=lambda x: x["share_over_targeted_model"])
    g = pred.groupby("segment_name").model_flag.apply(lambda f: (f == "over").mean())
    assert over["segment_name"] == g.idxmax()
    mi = dl.model_info()
    m = json.load(open(os.path.join(ROOT, "models", "metrics.json")))["test"]
    assert mi["held_out_test"]["model"]["WAPE"] == round(m["model"]["WAPE"], 4)


def test_aggregate_rules(dl):
    sales = pd.read_csv(os.path.join(ROOT, "data", "monthly_sales.csv"), encoding="utf-8-sig")
    tot = dl.aggregate("actual_try", "sum")["values"][0]["value"]
    assert tot == float(sales.actual_try.sum())
    by_brand = {v["group"]: v["value"] for v in dl.aggregate("actual_try", "sum", "brand")["values"]}
    assert by_brand["Beko"] == float(sales[sales.brand == "Beko"].actual_try.sum())
    assert "error" in dl.aggregate("profit")
    assert "error" in dl.aggregate("gap_try", "sum", "category")
    assert "error" in dl.aggregate("actual_try", "sum", "region")
    assert "error" in dl.aggregate("actual_try", "exec")
    assert dl.aggregate("actual_try", "sum", month_from="2027-03")["status"] == "out_of_range"


def test_same_numbers_as_dashboard(dl):
    """data_layer 12-month numbers == what the dashboard's default view computes from its embedded data."""
    html = open(os.path.join(ROOT, "dashboard", "index.html"), encoding="utf-8").read()
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))
    for i, d in enumerate(data["dealers"]):
        T = sum(sum(entry[0][12:24]) for entry in data["series"][i])
        P = sum(sum(c[12:24]) for c in data["pot"][i])
        r = dl.master.loc[d["id"]]
        assert T == r.target_12m_try
        assert abs(P - r.model_potential_12m_try) <= 0.5 * 7 * 12 + 1            # per-cell rounding in the dashboard
        assert d["seg"] == r.segment_id


def test_emperor_is_number_one(dl):
    top = dl.rank_dealers("actual_12m", "desc", 1)["rows"][0]
    assert top["dealer_name"] == "EMPEROR Sarp Sergin Ünal" and top["model_flag"] == "none"
