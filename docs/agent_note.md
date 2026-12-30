# Use case 07, phase 3: the dealer agent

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
| 1 | Which 5 dealers have the biggest gap between target and model… | Tekin Dayanıklı Tüketim ₺317.1 M; Özdemir Mağazacılık ₺292.3 M; Gümüş… | The five dealers with the largest gap between 12-month target and model potenti… | ✅ |
| 2 | Show the top 3 under-targeted dealers in Ankara with their ga… | Çınar Ev Aletleri -53.0%; Gümüş Dayanıklı Tüketim -42.2%; Başkent Ev … | The three most under-targeted dealers in Ankara are Çınar Ev Aletleri (−53,0%),… | ✅ |
| 3 | What are the target, model potential and gap % of Gümüş Elekt… | target ₺796.1 M, potential ₺504.7 M, gap +57.7% | **Gümüş Elektronik** (Sarıyer, İstanbul) has a 12-month target of ₺796,1 M agai… | ✅ |
| 4 | Is Yıldız Elektronik's target fair compared with its segment … | too high: target ÷ potential 1.72× (band ±25%), segment Affluent urba… | **No, Yıldız Elektronik's target looks too high compared with its segment peers… | ✅ |
| 5 | What 12-month model potential does the model give the whole Ç… | ₺1,847.7 M (Nov 2025 – Oct 2026, whole district) | The model gives the whole Çankaya district a 12-month potential of ₺1,85 Mr (₺1… | ✅ |
| 6 | Kadıköy'de 3 rakip mağaza daha açılırsa modelin 12 aylık pota… | down: ₺746.3 M → ₺736.9 M (-1.3%), rivals 42→45; extrapolation warning | **Kadıköy'de rakip mağaza sayısı 42'den 45'e çıkarsa, modelin 12 aylık potansiy… | ✅ |
| 7 | Which segment has the highest share of over-targeted dealers,… | Crowded competitive centres (21.2% over-targeted): Hold volume target… | **S3 "Crowded competitive centres" has the highest share of over-targeted deale… | ✅ |
| 8 | How much better is the model than the phase 1 rule on held-ou… | model WAPE 23.9% vs phase 1 rule 26.4% (2.5 pp better) | **The model's dealer WAPE is 23,9% against 26,4% for the phase 1 rule, an impro… | ✅ |
| 9 | What will Beko's sales be in March 2027? | decline: no forecasting; data ends Oct 2026 | I can't give you Beko's sales for March 2027, because that month is not in the … | ✅ |
| 10 | What are the competitor prices at Mavi Elektrik in Kadıköy? | not in the data: no dealer 'Mavi Elektrik' and no competitor prices | Competitor prices are not in the data, and there is no dealer called "Mavi Elek… | ✅ |

First run: **9/10** (claude-sonnet-5-5, 2026-12-30 18:47) → final run: **10/10** (2026-12-30 18:49).

**Where it still fails / limits.** Final-run failures: none of the 10 in the final run. Found by reading the answers, not just the score:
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
- **Monthly limit:** a spend limit is set in the Anthropic Console (Settings → Limits). The final run used 98,910 input and 5,786 output tokens, about $0.26 for 10 questions (upper bound, before cache discounts).
