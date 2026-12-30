"""
build_dashboard.py - reads data/*.csv and the phase 2 model outputs (models/*.json,
data/predictions.csv, models/crossfit_potential.csv), prints sanity checks / assertions,
and writes dashboard/index.html as ONE self-contained offline file (data embedded as
JSON, all JS/CSS inline, charts drawn as hand-written SVG - no external libraries).

The dashboard recomputes the descriptive metrics live in JavaScript so that every filter
works; the model potential is embedded per dealer × category × month (cross-fitted).

Run (after generate_data.py, split.py, train_model.py, segment.py):
    python scripts/build_dashboard.py            # Pantone Cotton Candy theme (default)
    python scripts/build_dashboard.py --theme pink
    python scripts/build_dashboard.py --theme darkred   # phase 1 dark-red colours
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
TEMPLATE = os.path.join(ROOT, "scripts", "dashboard_template.html")
OUT = os.path.join(ROOT, "dashboard", "index.html")

EMPEROR = "EMPEROR Sarp Sergin Ünal"
W = {"households": 0.40, "income": 0.30, "housing": 0.20, "rivals_inv": 0.10}
RULES = dict(over=1.25, under=0.80, chronic_att=0.85, chronic_months=3, chronic_window=6,
             underpen=70, outperf_att=1.15)
NEGATIVE = {"Over-targeted (rule)", "Over-targeted (model)", "Chronic miss", "Under-penetrated area"}

# optional alternative theme (phase 1 default = dark red); maps template colours 1:1
THEMES = {"pink": {"#8B1A1A": "#C42A7A", "#6B0F14": "#9E1F62", "#F3E3E3": "#FBE7F1", "#E3C4C4": "#F0C6DB",
                   "#4A0D12": "#5B1240", "#8E8E93": "#A6939D", "#1D1D1F": "#2B1A25", "#6E6E73": "#75636D",
                   "#D9DADD": "#E6D5DE", "#E5E5EA": "#F0E6EB", "#F2F2F4": "#FAF5F8", "#C7C7CC": "#D9C8D1",
                   "#FAFAFB": "#FDF8FB", "#F7F7F8": "#FBF3F7", "rgba(29,29,31": "rgba(43,26,37",
                   "#8b1a1a": "#C42A7A", "#6b0f14": "#9E1F62"},
          # PANTONE 13-2120 TN "Cotton Candy" (screen value #FFA9D6) as the brand fill with dark plum text on it;
          # a deeper cotton-candy rose (#C2366F) for text, lines and bars so they stay readable on white.
          "cottoncandy": {"#8b1a1a": "#FFA9D6", "#6b0f14": "#F48BC3", "#fffffe": "#4A1336",
                          "#8B1A1A": "#C2366F", "#6B0F14": "#9C2A5B", "#F3E3E3": "#FFE8F3", "#E3C4C4": "#FFC9E5",
                          "#4A0D12": "#5E1A45", "#8E8E93": "#A895A2", "#1D1D1F": "#2E1A28", "#6E6E73": "#77616F",
                          "#D9DADD": "#F0D9E5", "#E5E5EA": "#F7E9F0", "#F2F2F4": "#FFF5FA", "#C7C7CC": "#E5CCD9",
                          "#FAFAFB": "#FFF9FC", "#F7F7F8": "#FFF2F8", "rgba(29,29,31": "rgba(46,26,40"}}
theme = sys.argv[sys.argv.index("--theme") + 1] if "--theme" in sys.argv else "cottoncandy"   # default: Pantone Cotton Candy (also: pink, darkred)


def read(name, folder=DATA):
    return pd.read_csv(os.path.join(folder, name), encoding="utf-8-sig")


districts, dealers, sales = read("districts.csv"), read("dealers.csv"), read("monthly_sales.csv")
pred = read("predictions.csv")
pot = read("crossfit_potential.csv", MODELS)
metrics = json.load(open(os.path.join(MODELS, "metrics.json"), encoding="utf-8"))
segj = json.load(open(os.path.join(MODELS, "segments.json"), encoding="utf-8"))

ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok &= bool(cond)


# ------------------------------------------------------------ checks: shape & nulls
print("== Row counts")
months = sorted(sales.month.unique())
brands = ["Arçelik", "Beko"]
cats = ["Refrigerator", "Washing machine", "Dishwasher", "Oven/Cooker", "TV", "Air conditioner", "Small appliances"]
for nm, df in [("districts", districts), ("dealers", dealers), ("monthly_sales", sales), ("predictions", pred),
               ("crossfit_potential", pot)]:
    print(f"  {nm:<20} {len(df):>6}")
check(len(sales) == len(dealers) * len(months) * len(brands) * len(cats), "monthly_sales = dealers × 24 × 2 × 7")
check(len(months) == 24 and months[0] == "2024-11" and months[-1] == "2026-10", "24 months Nov 2024 – Oct 2026")
check(len(pot) == len(dealers) * len(months) * len(cats) and pot.potential_try.notna().all(), "potential for every dealer × month × category")
check(len(pred) == len(dealers) and pred.segment_id.notna().all() and (pred.segment_id != "").all(), "predictions.csv has every dealer with a segment")
for nm, df, keys in [("districts", districts, ["district_id", "province", "district", "region", "population", "households",
                                              "income_index", "new_housing_units_12m", "rival_stores"]),
                     ("dealers", dealers, ["dealer_id", "dealer_name", "district_id", "province", "dealer_type", "tier", "store_sqm"]),
                     ("monthly_sales", sales, ["month", "dealer_id", "brand", "category", "target_try", "actual_try", "units"])]:
    check(int(df[keys].isna().sum().sum()) == 0, f"{nm}: no nulls in key columns")

# ------------------------------------------------------------ catchment & phase 1 index
dd = dealers.merge(districts.drop(columns=["province"]), on="district_id", how="left")
dd["sqm_share"] = dd.store_sqm / dd.groupby("district_id").store_sqm.transform("sum")
dd["hh_c"] = dd.households * dd.sqm_share
dd["pop_c"] = dd.population * dd.sqm_share
dd["nh_c"] = dd.new_housing_units_12m * dd.sqm_share
dd["rival_density"] = dd.rival_stores / dd.households * 10000


def mm(x):
    return (x - x.min()) / (x.max() - x.min())


dd["pi"] = 100 * (W["households"] * mm(dd.hh_c) + W["income"] * mm(dd.income_index)
                  + W["housing"] * mm(dd.nh_c) + W["rivals_inv"] * (1 - mm(dd.rival_density)))
dd = dd.set_index("dealer_id")
dd["seg"] = pred.set_index("dealer_id").segment_id
pot_p = pot.pivot_table(index="dealer_id", columns="month", values="potential_try", aggfunc="sum")


def dealer_metrics(m_from, m_to):
    s = sales[(sales.month >= m_from) & (sales.month <= m_to)]
    m = dd.join(s.groupby("dealer_id")[["target_try", "actual_try"]].sum())
    m["P"] = pot_p.loc[:, m_from:m_to].sum(axis=1)
    reg = m.groupby("region").agg(rt=("target_try", "sum"), rpi=("pi", "sum"))
    m = m.join(reg, on="region")
    m["fair"] = m.rt * m.pi / m.rpi
    m["ratio"] = m.target_try / m.fair
    m["mratio"] = m.target_try / m.P
    m["att"] = m.actual_try / m.target_try
    m["sphh"] = m.actual_try / m.hh_c
    m["peer1"] = m.sphh / m.groupby(["province", "tier"]).sphh.transform("median") * 100
    m["peer"] = m.sphh / m.groupby("seg").sphh.transform("median") * 100
    win = [x for x in months if m_from <= x <= m_to][-RULES["chronic_window"]:]
    mon = s[s.month.isin(win)].groupby(["dealer_id", "month"])[["target_try", "actual_try"]].sum()
    mon["miss"] = mon.actual_try / mon.target_try < RULES["chronic_att"]
    m["miss"] = mon.groupby("dealer_id").miss.sum()
    band = metrics["band"]["band"]

    def flags(r):
        f = []
        if r.mratio > 1 + band: f.append("Over-targeted (model)")
        if r.mratio < 1 - band: f.append("Under-targeted (model)")
        if r.ratio > RULES["over"]: f.append("Over-targeted (rule)")
        if r.ratio < RULES["under"]: f.append("Under-targeted (rule)")
        if r.miss >= RULES["chronic_months"]: f.append("Chronic miss")
        if r.peer < RULES["underpen"]: f.append("Under-penetrated area")
        if r.att > RULES["outperf_att"] and r.ratio < RULES["under"]: f.append("Outperformer on soft target")
        return f

    m["flag_list"] = m.apply(flags, axis=1)
    return m


for label, (a, b) in {"Full period (Nov 2024 - Oct 2026)": (months[0], months[-1]),
                      "Dashboard default (last 12 months)": (months[12], months[-1])}.items():
    m = dealer_metrics(a, b)
    n = len(m)
    print(f"\n== Sanity checks - {label}")
    for fl in ["Over-targeted (model)", "Under-targeted (model)", "Over-targeted (rule)", "Under-targeted (rule)",
               "Chronic miss", "Under-penetrated area", "Outperformer on soft target"]:
        c = int(m.flag_list.apply(lambda x: fl in x).sum())
        print(f"  {fl:<30} {c:>3} dealers ({c / n:5.1%})")
    mo = m.flag_list.apply(lambda x: "Over-targeted (model)" in x).mean()
    mu = m.flag_list.apply(lambda x: "Under-targeted (model)" in x).mean()
    check(0.10 <= mo <= 0.25 and 0.10 <= mu <= 0.25, f"model flags over {mo:.0%} / under {mu:.0%} within 10–25%")
    print("  INFO  phase 1 rule flag shares are informational in phase 2 (the rule mis-reads the new built-in relationships)")
    check(m.pi.between(0, 100).all(), f"phase 1 potential index range {m.pi.min():.1f} - {m.pi.max():.1f} within 0-100")
    g = m.groupby("region")[["fair", "target_try"]].sum()
    check(np.allclose(g.fair, g.target_try), "sum of phase 1 fair targets = sum of targets in every region")
    srt = m.sort_values("actual_try", ascending=False)
    e = m[m.dealer_name == EMPEROR].iloc[0]
    print(f"  EMPEROR: actual ₺{e.actual_try / 1e6:,.1f}M (runner-up ₺{srt.actual_try.iloc[1] / 1e6:,.1f}M), model potential "
          f"₺{e.P / 1e6:,.1f}M, attainment {e.att:.1%}, segment peer {e.peer:.0f}, phase 1 peer {e.peer1:.0f}, "
          f"target÷potential {e.mratio:.2f}, rule ratio {e.ratio:.2f}, flags {e.flag_list}")
    check(srt.dealer_name.iloc[0] == EMPEROR, "EMPEROR is #1 by total actual sales")
    check(e.att >= 1.10, "EMPEROR attainment >= 110%")
    check(e.peer >= 130 and e.peer1 >= 130, "EMPEROR peer index >= 130 (segment and phase 1 peers)")
    check(not (set(e.flag_list) & NEGATIVE), "EMPEROR has no negative flags")
    check(e.actual_try > e.P, "EMPEROR actual > model potential (outperforms its catchment)")

# ------------------------------------------------------------ embed data
series = []
for did in dealers.dealer_id:
    s = sales[sales.dealer_id == did]
    entry = []
    for b in brands:
        for c in cats:
            x = s[(s.brand == b) & (s.category == c)].sort_values("month")
            entry.append([x.target_try.astype(int).tolist(), x.actual_try.astype(int).tolist()])
    series.append(entry)
potarr = []
pp = pot.pivot_table(index=["dealer_id", "category"], columns="month", values="potential_try")
for did in dealers.dealer_id:
    potarr.append([pp.loc[(did, c)].round(0).astype(int).tolist() for c in cats])
bs = sales.groupby(["brand", "category"]).actual_try.sum().unstack()
brand_share = [(bs.loc[b] / bs.sum()).reindex(cats).round(4).tolist() for b in brands]

dlist = []
for did, r in dd.iterrows():
    dlist.append(dict(id=did, name=r.dealer_name, district_id=r.district_id, district=r.district, province=r.province,
                      region=r.region, type=r.dealer_type, tier=r.tier, sqm=int(r.store_sqm), year=int(r.opening_year),
                      rep=r.sales_rep, share=round(r.sqm_share, 4), hh=round(r.hh_c, 1), pop=round(r.pop_c, 1),
                      inc=float(r.income_index), nh=round(r.nh_c, 2), rd=round(r.rival_density, 4),
                      hhs=float(r.avg_household_size), urban=int(r.urban_flag), seg=r.seg))
# held-out predictions (saved by train_model.py; re-scored live under filters - no new test evaluation)
tp = read("test_predictions.csv", MODELS)
didx = {d: i for i, d in enumerate(dealers.dealer_id)}
midx = {m: i for i, m in enumerate(months)}
test_rows = [[didx[r.dealer_id], midx[r.month], cats.index(r.category), round(r.pred_real_try), round(r.base_rule_try), round(r.base_peer_try)]
             for r in tp.itertuples()]
cpi = read("price_index.csv").set_index("month").cpi_index.reindex(months).round(3).tolist()
# likely-reason helper: catchment features far (|z| > 2) from the training dealers (same rule as train_model.py)
split = json.load(open(os.path.join(DATA, "split.json"), encoding="utf-8"))
cf = pd.DataFrame({"catchment size": dd.hh_c, "income": dd.income_index, "new-housing rate": dd.nh_c / dd.hh_c * 1000,
                   "rival density": dd.rival_density, "household size": dd.avg_household_size})
trn = cf.loc[split["train_dealers"]]
z = (cf - trn.mean()) / trn.std()
unusual = {d: ", ".join(f"{k} {'high' if v > 0 else 'low'}" for k, v in z.loc[d].items() if abs(v) > 2)
           for d in split["test_dealers"]}
unusual = {d: v for d, v in unusual.items() if v}
check(len(test_rows) == metrics["split"]["test_rows"], f"{len(test_rows)} held-out rows embedded for filtered evaluation")

segs_dash = {k: segj[k] for k in ("k", "elbow_k", "best_silhouette_k", "reason", "features", "curve", "segments",
                                   "test_errors_by_segment")}
model = {"band": metrics["band"], "test": metrics["test"], "beats": metrics["model_beats_baselines"],
         "selection": metrics["selection"], "split": metrics["split"], "evaluated_at": metrics["test_evaluated_at"],
         "importance": metrics["importance"], "pdp": metrics["pdp"], "errors": metrics["errors"],
         "top_misses": metrics["top_misses"], "test_scatter": metrics["test_scatter"],
         "features": metrics["features"], "dropped": metrics["dropped"], "segments": segs_dash,
         "test_rows": test_rows, "unusual": unusual}
payload = dict(months=months, brands=brands, cats=cats, dealers=dlist, districts=districts.to_dict(orient="records"),
               series=series, pot=potarr, brandShare=brand_share, model=model, cpi=cpi,
               built=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
               agent_url=os.environ.get("AGENT_URL", ""))   # hosted agent link shown when the panel is offline

with open(TEMPLATE, encoding="utf-8") as fh:
    html = fh.read()
if theme in THEMES:
    for a, b in THEMES[theme].items():
        html = html.replace(a, b)
blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=float)
assert "/*__DATA__*/null" in html
html = html.replace("/*__DATA__*/null", blob)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(html)
print(f"\nWrote {OUT} ({os.path.getsize(OUT) / 1024:,.0f} KB, theme {theme})")
if not ok:
    print("SOME CHECKS FAILED")
    sys.exit(1)
print("All checks passed.")
