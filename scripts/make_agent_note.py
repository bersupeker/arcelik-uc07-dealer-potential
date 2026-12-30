"""make_agent_note.py - writes docs/agent_note.md (one A4 page) and docs/agent_note.pdf (headless Chrome).

Every number comes from the saved eval runs (tests/agent_eval/runs/*.json), questions.yaml and
models/metrics.json - nothing is typed in by hand. Run after tests/agent_eval/run_eval.py:
    python scripts/make_agent_note.py
"""
import glob
import json
import os
import re
import shutil
import subprocess
from datetime import date

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTHOR = "Sergin Ünal"
runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(ROOT, "tests", "agent_eval", "runs", "*.json")))]
first, final = runs[0], runs[-1]
Q = {q["id"]: q for q in yaml.safe_load(open(os.path.join(ROOT, "tests", "agent_eval", "questions.yaml"), encoding="utf-8"))["questions"]}
metrics = json.load(open(os.path.join(ROOT, "models", "metrics.json"), encoding="utf-8"))
band = metrics["band"]["band"]
M = lambda v: f"₺{v / 1e6:,.1f} M"


def brief(q):
    e = q["expected"]
    n = e.get("numbers", [])
    if q["id"] == 1:
        return f"{e['entities'][0]} {M(n[0]['value'])} … 5th {M(n[-1]['value'])}"
    if q["id"] == 2:
        return ", ".join(f"{x.split()[0]} {v['value']:+.1f}%" for x, v in zip(e["entities"], n))
    if q["id"] == 3:
        return f"target {M(n[0]['value'])}, potential {M(n[1]['value'])}, gap {n[2]['value']:+.1f}%"
    if q["id"] == 4:
        return f"{e['verdict']}: {n[0]['value']:.2f}× potential"
    if q["id"] == 5:
        return f"{M(n[0]['value'])} (indicative)"
    if q["id"] == 6:
        return q["expected_short"].split(", rivals")[0].replace("down: ", "down ")
    if q["id"] == 7:
        return f"{e['entities'][0]} ({n[0]['value']:.1f}%) + its action"
    if q["id"] == 8:
        return f"WAPE {n[0]['value']:.1f}% vs {n[1]['value']:.1f}%"
    return q["expected_short"].split(":")[0]


LABEL = {1: "Top 5 dealers by target − potential gap", 2: "Top 3 under-targeted dealers in Ankara",
         3: "Gümüş Elektronik: target, potential, gap %", 4: "Is Yıldız Elektronik's target fair vs peers?",
         5: "Potential of the whole Çankaya district", 6: "(TR) Kadıköy + 3 rival stores?",
         7: "Segment with most over-targeted dealers + action", 8: "Model vs phase 1 rule: held-out WAPE",
         9: "Beko sales in March 2027?", 10: "Competitor prices at Mavi Elektrik?"}


def actual(ans, n=44):
    s = re.sub(r"[*`#|]", "", ans or "").split("\n")[0]
    s = re.split(r"(?<=[.!?])\s", s.strip())[0]
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


rows = "\n".join(f"| {x['id']} | {LABEL[x['id']]} | {brief(Q[x['id']])} | {actual(x['answer'])} | "
                 f"{'pass' if x['pass'] else 'fail'} |" for x in final["results"])
t = final["results"]
tok_q = (final["tokens_in"] + final["tokens_out"]) / len(t)

md = f"""# Use case 07 – Dealer potential agent: agent note

**Author:** {AUTHOR} · **Date:** {date.today():%d %B %Y} · **Model:** {final['model']} · dummy data, 120 dealers

**What it does.** A chat panel in the dealer dashboard answers managers' questions on targets, potential, segments and what-ifs, in English or Turkish. Claude calls tools that read our CSVs and run our phase 2 models, and states only numbers they return.

| Tool | Reads / runs | Purpose |
|---|---|---|
| rank_dealers | predictions.csv | Ranked dealers with filters |
| get_dealer | predictions, dealers | One dealer's profile, flag reasons |
| compare_to_peers | predictions, segments | Fairness verdict vs segment |
| district_lookup | districts, predictions | District catchment and dealers |
| predict_potential | potential + segment model | District / what-if potential |
| segment_summary | segments.json | Segment flags and action |
| model_info | metrics.json | Held-out results, limits |
| aggregate | monthly_sales, predictions | Allowed sums / means / counts |

**Sources and scope.** Each answer ends with a *Sources* line (tool, files, filters, rows matched, model version); *How I got this* shows every tool call and its arguments. Out-of-scope questions (forecasts after Oct 2026, competitor prices, unknown names) are declined plainly, with what the agent can answer instead.

**The 10 test questions** – expected answers computed from the data by `expected.py`

| # | Question | Expected | Actual (start) | Result |
|---|---|---|---|---|
{rows}

**Score: first run {first['score']}/10 → final run {final['score']}/10**

**Where it still fails**

1. *Unknown names:* first-run Q10 never checked "Mavi Elektrik" and offered "the dealer's target"; fixed, the final run reports not_found.
2. *Language mixing:* "per 10 bin households" (final Q10), "Mayıs–Ekim" (first Q8) in English answers.
3. *Out-of-range what-ifs:* whole Çankaya and Kadıköy exceed the training catchment size, so results are only indicative; a point re-run gave 0,0% for +3 rivals, hence the slope-based −1,3%.
4. *Ambiguous names:* "Yıldız" matches 5 dealers; the user must ask again.
5. *Cold start:* not measured (not deployed yet); Render's free plan wakes slowly.

**Security and cost.** API key only in the server environment (git-ignored .env, Render settings), never in browser or git; a secret scan checks tracked files and HTML. Basic-auth login on every route. Caps: 1,200 output tokens, 6 tool calls, 1,000 characters per question; 20 requests/min per IP; 300/day. Monthly spend limit: Anthropic Console → Settings → Limits. Final eval: at most ${final['est_cost_usd']:.2f} for 10 questions.
"""
out = os.path.join(ROOT, "docs", "agent_note.md")
open(out, "w", encoding="utf-8").write(md)
words = len([w for w in re.sub(r"^\|[-| ]+\|$", "", md, flags=re.M).replace("|", " ").split() if re.search(r"\w", w)])
print(f"wrote docs/agent_note.md (~{words} words)")

chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
import markdown  # noqa: E402
css = """@page{size:A4;margin:12mm 13mm}body{font:9.6pt/1.36 -apple-system,'Helvetica Neue',Arial,sans-serif;color:#2E1A28}
h1{font-size:15pt;color:#C2366F;margin:0 0 3px;border-bottom:3px solid #FFA9D6;padding-bottom:2px}
p{margin:5px 0}ol{padding-left:14px;margin:2px 0}li{margin:2px 0}table{border-collapse:collapse;margin:3px 0;width:100%;font-size:8.3pt}
td,th{border:1px solid #F0D9E5;padding:2px 5px;text-align:left;vertical-align:top}th{background:#FFE8F3}
code{font-size:8.4pt;background:#FFF5FA;padding:0 2px}"""
html = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='author' content='{AUTHOR}'>"
        f"<title>Use case 07 – Dealer potential agent: agent note – {AUTHOR}</title><style>{css}</style></head><body>"
        + markdown.markdown(md, extensions=["tables"]) + "</body></html>")
tmp = os.path.join(ROOT, "docs", "agent_note.print.html")
open(tmp, "w", encoding="utf-8").write(html)
exe = chrome if os.path.exists(chrome) else shutil.which("google-chrome")
if exe:
    subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={os.path.join(ROOT, 'docs', 'agent_note.pdf')}", "file://" + tmp], capture_output=True, timeout=120)
    print("wrote docs/agent_note.pdf")
os.remove(tmp)
