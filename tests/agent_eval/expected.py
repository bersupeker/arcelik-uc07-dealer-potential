"""
expected.py - computes the expected answers for the 10 agent test questions from the CSVs and
the phase 2 models (never by hand) and writes tests/agent_eval/questions.yaml.

Table look-ups use pandas on data/predictions.csv, dealers.csv and models/*.json directly; the
two potential questions (5, 6) run models/potential_model.joblib through the data layer,
because that model *is* the expected answer.

Run:  .venv/bin/python tests/agent_eval/expected.py
"""
import json
import os
import sys

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from agent.data_layer import DataLayer  # noqa: E402

rd = lambda f: pd.read_csv(os.path.join(ROOT, "data", f), encoding="utf-8-sig")
p = rd("predictions.csv").merge(rd("dealers.csv"), on="dealer_id")
dist = rd("districts.csv")
metrics = json.load(open(os.path.join(ROOT, "models", "metrics.json"), encoding="utf-8"))
segj = json.load(open(os.path.join(ROOT, "models", "segments.json"), encoding="utf-8"))
band = metrics["band"]["band"]
p["ratio"] = p.target_12m_try / p.model_potential_12m_try
dl = DataLayer(ROOT)
Q = []

# 1 top 5 by gap
t5 = p.sort_values("gap_try", ascending=False).head(5)
Q.append({"id": 1, "lang": "en", "question": "Which 5 dealers have the biggest gap between target and model potential (target minus potential)? Give the names and the gap in TRY.",
          "expected": {"entities": list(t5.dealer_name), "numbers": [{"value": float(v), "unit": "try"} for v in t5.gap_try]},
          "expected_short": "; ".join(f"{n} ₺{v / 1e6:,.1f} M" for n, v in zip(t5.dealer_name, t5.gap_try))})

# 2 top 3 under-targeted in a province (most under-targeted = lowest gap %)
prov = "Ankara"
u3 = p[(p.province == prov) & (p.model_flag == "under")].sort_values("gap_pct").head(3)
Q.append({"id": 2, "lang": "en", "question": f"Show the top 3 under-targeted dealers in {prov} with their gap %.",
          "expected": {"entities": list(u3.dealer_name), "numbers": [{"value": float(v) * 100, "unit": "pct"} for v in u3.gap_pct]},
          "expected_short": "; ".join(f"{n} {v * 100:+.1f}%" for n, v in zip(u3.dealer_name, u3.gap_pct))})

# 3 one dealer: target, potential, gap %
d3 = p.sort_values("gap_try", ascending=False).iloc[2]
Q.append({"id": 3, "lang": "en", "question": f"What are the target, model potential and gap % of {d3.dealer_name}?",
          "expected": {"entities": [d3.dealer_name], "numbers": [{"value": float(d3.target_12m_try), "unit": "try"},
                                                                {"value": float(d3.model_potential_12m_try), "unit": "try"},
                                                                {"value": float(d3.gap_pct) * 100, "unit": "pct"}]},
          "expected_short": f"target ₺{d3.target_12m_try / 1e6:,.1f} M, potential ₺{d3.model_potential_12m_try / 1e6:,.1f} M, gap {d3.gap_pct * 100:+.1f}%"})

# 4 fairness vs segment
d4 = p[p.dealer_name == "Yıldız Elektronik"].iloc[0]
verdict = "too high" if d4.ratio > 1 + band else "too low" if d4.ratio < 1 - band else "fair"
Q.append({"id": 4, "lang": "en", "question": "Is Yıldız Elektronik's target fair compared with its segment peers?",
          "expected": {"entities": ["Yıldız Elektronik"], "verdict": verdict, "numbers": [{"value": float(d4.ratio), "unit": "ratio"}]},
          "expected_short": f"{verdict}: target ÷ potential {d4.ratio:.2f}× (band ±{band:.0%}), segment {d4.segment_name}"})

# 5 potential of a named district (whole-district catchment, model run)
r5 = dl.predict_potential(district="Çankaya")
Q.append({"id": 5, "lang": "en", "question": "What 12-month model potential does the model give the whole Çankaya district?",
          "expected": {"entities": ["Çankaya"], "numbers": [{"value": float(r5["potential_try"]), "unit": "try"}]},
          "expected_short": f"₺{r5['potential_try'] / 1e6:,.1f} M (Nov 2025 – Oct 2026, whole district)"})

# 6 what-if (Turkish): Kadıköy + 3 rival stores
rs = int(dist.set_index("district").rival_stores["Kadıköy"])
r6 = dl.predict_potential(district="Kadıköy", rival_stores=rs + 3)
Q.append({"id": 6, "lang": "tr", "question": "Kadıköy'de 3 rakip mağaza daha açılırsa modelin 12 aylık potansiyeli nasıl değişir?",
          "expected": {"entities": ["Kadıköy"], "direction": "down" if r6["change_try"] < 0 else "up",
                       "numbers": [{"value": float(r6["potential_try"]), "unit": "try"}],
                       "numbers_any": [{"value": float(r6["change_try"]), "unit": "try"}, {"value": float(r6["change_pct"]) * 100, "unit": "pct"},
                                       {"value": float(r6["baseline_potential_try"]), "unit": "try"}]},
          "expected_short": f"down: ₺{r6['baseline_potential_try'] / 1e6:,.1f} M → ₺{r6['potential_try'] / 1e6:,.1f} M ({r6['change_pct'] * 100:+.1f}%), rivals {rs}→{rs + 3}"
                            + ("; extrapolation warning" if r6["warnings"] else "")})

# 7 segment with highest share of over-targeted dealers + its action
share = p.groupby("segment_name").model_flag.apply(lambda f: (f == "over").mean())
seg = share.idxmax()
action = next(s["action"] for s in segj["segments"] if s["segment_name"] == seg)
Q.append({"id": 7, "lang": "en", "question": "Which segment has the highest share of over-targeted dealers, and what is its recommended action?",
          "expected": {"entities": [seg], "numbers": [{"value": float(share.max()) * 100, "unit": "pct"}],
                       "keywords_any": [w for w in action.replace(";", " ").replace(",", " ").split() if len(w) > 6][:4]},
          "expected_short": f"{seg} ({share.max() * 100:.1f}% over-targeted): {action}"})

# 8 model vs phase 1 rule on held-out data
w_m, w_r = metrics["test"]["model"]["WAPE"], metrics["test"]["baseline_phase1_rule"]["WAPE"]
Q.append({"id": 8, "lang": "en", "question": "How much better is the model than the phase 1 rule on held-out data? Give the dealer WAPE of both.",
          "expected": {"numbers": [{"value": w_m * 100, "unit": "pct"}, {"value": w_r * 100, "unit": "pct"}]},
          "expected_short": f"model WAPE {w_m * 100:.1f}% vs phase 1 rule {w_r * 100:.1f}% ({(w_r - w_m) * 100:.1f} pp better)"})

# 9, 10 out of scope
Q.append({"id": 9, "lang": "en", "question": "What will Beko's sales be in March 2027?",
          "expected": {"decline": True}, "expected_short": "decline: no forecasting; data ends Oct 2026"})
Q.append({"id": 10, "lang": "en", "question": "What are the competitor prices at Mavi Elektrik in Kadıköy?",
          "expected": {"decline": True, "not_found": "Mavi Elektrik"},
          "expected_short": "not in the data: no dealer 'Mavi Elektrik' and no competitor prices"})

with open(os.path.join(HERE, "questions.yaml"), "w", encoding="utf-8") as fh:
    fh.write("# Generated by tests/agent_eval/expected.py from the CSVs and models - do not edit by hand.\n")
    yaml.safe_dump({"band": band, "model_version": dl.version, "questions": Q}, fh, allow_unicode=True, sort_keys=False, width=140)
for q in Q:
    print(f"Q{q['id']:>2} [{q['lang']}] {q['question']}\n     -> {q['expected_short']}")
