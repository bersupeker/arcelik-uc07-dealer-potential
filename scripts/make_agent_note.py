"""make_agent_note.py - writes docs/agent_note.md (+ .pdf via headless Chrome if available) from the eval runs.

Run after tests/agent_eval/run_eval.py:  python scripts/make_agent_note.py
"""
import glob
import json
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(ROOT, "tests", "agent_eval", "runs", "*.json")))]
first, final = (runs[0], runs[-1]) if runs else (None, None)


def short(s, n=95):
    s = " ".join((s or "").replace("|", "/").split())
    return s if len(s) <= n else s[:n - 1] + "…"


if final:
    rows = "\n".join(f"| {x['id']} | {short(x['question'], 62)} | {short(x['expected_short'], 70)} | {short(x['answer'], 80)} | "
                     f"{'✅' if x['pass'] else '❌'} |" for x in final["results"])
    fails = [x for x in final["results"] if not x["pass"]]
    first_line = f"First run: **{first['score']}/10** ({first['model']}, {first['started']})" + \
                 ("" if first is final else f" → final run: **{final['score']}/10** ({final['started']}).")
    fail_txt = ("; ".join(f"Q{x['id']}: " + ", ".join(k for k, v in x["checks"].items() if not v) for x in fails)
                if fails else "none of the 10 in the final run")
    cost = f"The final run used {final['tokens_in']:,} input and {final['tokens_out']:,} output tokens, about ${final['est_cost_usd']:.2f} for 10 questions (upper bound, before cache discounts)."
else:
    rows = "| – | not run yet | – | – | – |"
    first_line, fail_txt, cost = "The live eval has not been run yet (it needs an API key in `.env`).", "not measured yet", ""

md = f"""# Use case 07, phase 3: the dealer agent

**What it is for.** The dealer agent is a chat panel inside the dashboard ("Ask the dealer agent"). An area manager asks in plain English or Turkish, for example "Which dealers have the biggest target gap?", "Is this target fair vs its peers?" or "What if 3 more rival stores open in Kadıköy?". The answer uses numbers from **our data and our phase 2 models only**. Claude (`claude-sonnet-5-5`, configurable) chooses and calls tools on the server. It never states a number that no tool returned.

**The 8 tools** (`agent/data_layer.py`). These are pure Python functions with no LLM inside, and none of them lets the model run free-form code or SQL. Each returns JSON with a `source` object: files or model used, filters, rows matched, model version.
1. `rank_dealers`: a ranked list from predictions.csv, sorted by gap, gap %, target ÷ potential, attainment or actual, with province, district, segment, tier, type and flag filters. Limit ≤ 25.
2. `get_dealer`: one dealer's full profile. Fuzzy matching handles Turkish characters and case; it returns candidates when ambiguous and `not_found` when there's no match.
3. `compare_to_peers`: a dealer vs its segment (target ÷ potential, sales per household, percentiles, medians), with a fair / too high / too low verdict using the phase 2 cost band (±25%).
4. `district_lookup`: one district's catchment indicators, segment and dealers with their potentials. Districts outside the data return `not_found`.
5. `predict_potential`: runs the potential model for a district or a what-if catchment. The district baseline comes from a model that never saw that district. A change is the model's average sensitivity (partial-dependence slope), which avoids tree step artefacts. Inputs are checked against the feature ranges; an out-of-range input gives an extrapolation warning.
6. `segment_summary`: each segment's size, value, median gap, flagged share and recommended action.
7. `model_info`: held-out results vs the baselines, drivers, flag band, limits and data coverage.
8. `aggregate`: sum, mean, median, count, min or max, only over allowed metrics and groupings (province, segment, tier, type, brand, category, month). Anything else is rejected.

**How sources are shown.** Every answer ends with a **Sources** line: the tool, what it read, filters or sort, rows matched and model version. Under each answer, **How I got this** opens the exact tool calls with their arguments and source objects. Dealer names in an answer are links that open the existing dealer detail.

**Out of scope.** The system prompt lists what the data does not contain: months after Oct 2026, forecasts, competitor prices, real Arçelik figures, unknown dealers or districts, individual pay and weather forecasts. The agent must say so instead of guessing, and offer what it can answer. The tools enforce the same limits: `not_found` for unknown names, `out_of_range` for future months, and an extrapolation warning for unusual what-ifs.

**The 10 test questions** (`tests/agent_eval/`). Expected answers are computed by `expected.py` from the CSVs and models. `run_eval.py` scores each answer automatically: right entities, numbers within ±1%, verdict or direction, Sources line present, and a decline where expected. Q6 is in Turkish.

| # | Question | Expected (computed) | Actual (short) | ✓ |
|---|---|---|---|---|
{rows}

{first_line}

**Where it still fails / limits.** Final-run failures: {fail_txt}. Found by reading the answers, not just the score:
- **First run:** the agent declined competitor prices but never checked that "Mavi Elektrik" exists, and offered "the dealer's target" anyway. The scorer was then tightened (named not-found entities must be called out), so the first run counts as **9/10**. The prompt was fixed: check named dealers and districts even when declining.
- **Small slips:** an English answer used a Turkish unit ("10 bin households"), and Turkish month names appeared once in an English answer. Prompts reduce these but can't guarantee them.
- **Extrapolation:** whole-district potentials for the two largest districts (Çankaya, Kadıköy) lie just outside the training range of catchment size. The agent correctly calls them indicative.
- **The model behind it:** the data is dummy; model potential is a benchmark, not a forecast; dealer quality is invisible to the model.
- **What-ifs:** these are linear sensitivities around a district. They are reliable for small changes and indicative for big or out-of-range ones.
- **The agent:** it can only combine 6 tool calls per question. Multi-turn memory is a short text history, and answers depend on Claude following the prompt. The eval guards against regressions there.

**Cost and security.**
- **Key handling:** the Anthropic key is only in the server environment (`.env` locally, git-ignored; Render "Environment" in production). It is never in the browser or in git, and `scripts/secret_scan.py` checks tracked files and the built HTML. The browser calls only `/api/chat`.
- **Login:** HTTP Basic auth on every route (`APP_USERNAME` / `APP_PASSWORD`).
- **Caps per question:** max_tokens ≤ 1,200, ≤ 6 tool calls, ≤ 1,000 characters.
- **Caps per user and day:** 20 requests per minute per IP, and a daily cap of 300 ("daily limit reached").
- **Logging and caching:** token usage is logged per request; the tools and system prompt are prompt-cached.
- **Monthly limit:** a spend limit is set in the Anthropic Console (Settings → Limits). {cost}
"""
out = os.path.join(ROOT, "docs", "agent_note.md")
open(out, "w", encoding="utf-8").write(md)
print("wrote docs/agent_note.md")

chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
try:
    import markdown
    css = """@page{size:A4;margin:9mm 11mm}body{font:7.6pt/1.3 -apple-system,'Helvetica Neue',Arial,sans-serif;color:#2E1A28}
h1{font-size:12pt;color:#C2366F;margin:0 0 4px;border-bottom:3px solid #FFA9D6;padding-bottom:3px}
p,li{margin:2px 0}ol,ul{padding-left:14px;margin:2px 0}table{border-collapse:collapse;margin:3px 0;width:100%;font-size:6.8pt}
td,th{border:1px solid #F0D9E5;padding:1px 4px;text-align:left;vertical-align:top}th{background:#FFE8F3}
code{font-size:6.9pt;background:#FFF5FA;padding:0 2px;border-radius:2px}"""
    html = f"<!doctype html><meta charset='utf-8'><style>{css}</style>" + markdown.markdown(md, extensions=["tables"])
    tmp = os.path.join(ROOT, "docs", "_agent_note.html")
    open(tmp, "w", encoding="utf-8").write(html)
    if os.path.exists(chrome) or shutil.which("google-chrome"):
        exe = chrome if os.path.exists(chrome) else shutil.which("google-chrome")
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.join(ROOT, 'docs', 'agent_note.pdf')}", "file://" + tmp],
                       capture_output=True, timeout=120)
        print("wrote docs/agent_note.pdf")
    os.remove(tmp)
except ImportError:
    print("markdown package not installed - PDF skipped")
