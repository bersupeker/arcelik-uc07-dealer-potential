# Arçelik AI use case 07: dealer potential, fair targets & incentive design

This project compares each dealer's sales target with what its catchment can support.
- **Phase 1** is descriptive: a hand-weighted potential index, rule-based flags and a BI dashboard.
- **Phase 2** adds two scikit-learn models: a supervised **model potential** (catchment → sales) that replaces the hand-set weights, and unsupervised **segments** (k-means on catchment) used as fair peer groups.
- **Phase 3** adds an **AI agent**: a chat panel in the dashboard ("Ask the dealer agent"). Managers ask in plain English or Turkish; the agent (Claude, via the Anthropic API on the server) answers only with numbers returned by 8 tools that read this data and run the phase 2 models, and shows where each number came from.

**All data is dummy.** Author: Sergin Ünal.

## For graders
- **Dashboard with the agent:** `<DASHBOARD LINK – e.g. https://arcelik-dealer-agent.onrender.com>` (free plan: the first request after idling can take about a minute while the service wakes)
- **Login:** username `<USERNAME>` · password `<PASSWORD>` (given in the hand-in, not stored in this repo)
- **Static copy without the agent:** `dashboard/index.html` (double-click) or the GitHub Pages link. The chat panel shows "Agent offline – open the hosted link".
- **Hand-in documents:** `docs/agent_note.pdf` (phase 3, one page) · `docs/agent_eval_results.md` (10 test questions, first run 9/10 → final run 10/10) · `docs/model_note.pdf` (phase 2) · `docs/one_page_note.pdf` (phase 1) · `docs/demo_script.md`
- **Try:** "Which 5 dealers have the biggest target gap?", "Is Yıldız Elektronik's target fair vs its peers?", "What if 3 more rival stores open in Kadıköy?", "What will Beko's sales be in March 2027?" (should be declined).

## Open the dashboard
- **With the agent:** the hosted link on Render (see *Deploy*), behind a login. Graders: the username and password are given in the hand-in, not in this repo.
- **Without the agent:** double-click `dashboard/index.html`, or open the GitHub Pages copy. Everything works offline except the chat panel, which says "Agent offline – open the hosted link".

Pages: Overview · Catchment (phase 1 view) · Target fairness (model ↔ rule toggle) · Segments · Model · Dealers · Methodology, plus the agent panel.

## Run the agent locally
```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env          # then edit .env in your editor: ANTHROPIC_API_KEY, APP_USERNAME, APP_PASSWORD
.venv/bin/uvicorn agent.server:app --port 8000
open http://127.0.0.1:8000    # browser asks for the APP_USERNAME / APP_PASSWORD login
```
- Put the key **only** in `.env`. It is git-ignored, and `python scripts/secret_scan.py` checks that no key-like string is in any tracked file or the built HTML.
- Never paste keys into chats, issues or commits. If one leaks, revoke it in the Console straight away.
- `AGENT_FAKE_LLM=1` starts the server with a scripted test double (no API calls), used by the UI test only.

| Env var | Meaning | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Anthropic API key, server only | – (required) |
| `MODEL_NAME` | Claude model | `claude-sonnet-5-5` (cheaper: `claude-haiku-5-5`) |
| `APP_USERNAME`, `APP_PASSWORD` | HTTP Basic login for every page and `/api/chat` | – (required; without them every route returns 503) |
| `DAILY_REQUEST_CAP` | chat requests per UTC day, then "daily limit reached" | `300` |

**Cost guards in code** (`agent/server.py`):
- `max_tokens` ≤ 1,200 per reply
- at most 6 tool calls per question
- message ≤ 1,000 characters
- 20 requests per minute per IP
- the daily cap above

Token usage is logged per request to `logs/usage.jsonl` (git-ignored). The prompt prefix (tools + system prompt) is stable and prompt-cached.

## Deploy on Render (free web service)
1. **Push the repo** to GitHub. It already contains `render.yaml`, `Procfile`, the pinned `requirements.txt` and the built `dashboard/index.html`, data and models.
2. **Create the service:** at **render.com**, sign in with GitHub → **New → Blueprint** → pick this repository → **Apply**. `render.yaml` creates the free web service `arcelik-dealer-agent`. Alternatively use **New → Web Service** with build command `pip install -r requirements.txt` and start command `uvicorn agent.server:app --host 0.0.0.0 --port $PORT`.
3. **Set the secrets:** in the service go to **Environment** and fill the three secret variables `ANTHROPIC_API_KEY`, `APP_USERNAME` and `APP_PASSWORD`. `MODEL_NAME`, `DAILY_REQUEST_CAP` and `PYTHON_VERSION` are preset. Click **Save changes**; Render redeploys.
4. **Open the app:** open `https://arcelik-dealer-agent.onrender.com` (your URL is shown at the top of the service). The browser asks for the login. On the free plan, the first request after 15 minutes idle takes about a minute while the service wakes up.
5. **Optional, show the hosted link offline:** rebuild with `AGENT_URL=https://<your-app>.onrender.com python scripts/build_dashboard.py` and push. The offline copies (file / GitHub Pages) then show the hosted link.

### Monthly spend limit (Anthropic Console)
Do this before sharing the link. The code caps protect a single day; this caps the month.
1. Sign in at **console.anthropic.com** with the account that owns the API key.
2. Go to **Settings → Limits**.
3. Under **Spend limit**, click **Change limit** (or **Set limit**), enter a monthly amount (for example **$10**) and **Save**. Requests are refused once the month's spend reaches it.
4. Optional: on the same page add an **email notification** at a lower amount (for example $5).
5. Optional: create a separate **workspace** for this app (Settings → Workspaces), give it its own limit, and create the key inside that workspace (Settings → API keys → Create key), so the app can never spend more than that workspace allows.

The free Render instance restarts on deploys and after sleeping, which also resets the in-memory rate limiter and the daily counter file. The Console limit is the guard that cannot be reset.

## Tests and evaluation
```bash
.venv/bin/python -m pytest -q                         # data layer, server (mocked LLM: auth, caps, limits), scorer, secret scan
python scripts/test_agent_ui.py                        # Playwright: chat panel, sources box, dealer click, offline message
.venv/bin/python tests/agent_eval/expected.py          # expected answers from the CSVs/models -> questions.yaml
.venv/bin/python tests/agent_eval/run_eval.py --label final   # asks the running server -> docs/agent_eval_results.md
```

## Rebuild data and models from a clean state
```bash
python scripts/run_all.py                    # generate_data → split → train_model → segment → build_dashboard
python scripts/train_model.py --save-only    # phase 3: models/potential_model.joblib + feature_spec.json (no test evaluation)
```
`train_model.py` refuses to evaluate the test set twice; `--save-only` never touches the test lock. `notebooks/phase2_walkthrough.ipynb` walks through phase 2.

## Folder structure
```
agent/       server.py (FastAPI + agent loop), data_layer.py (the 8 tools, no LLM), prompts.py, fake_llm.py (test double)
tests/       test_data_layer.py, test_server.py, test_scoring.py, test_secrets.py, agent_eval/ (questions, expected, run_eval, runs)
data/        districts, dealers, monthly_sales, weather, price_index, housing, predictions (.csv), split.json, data_dictionary.md
models/      metrics.json, segments.json, selection.json, potential_model.joblib, feature_spec.json, segment_model.joblib, …
scripts/     pipeline (generate_data, split, train_model, segment, build_dashboard, run_all), dashboard_template.html,
             test_dashboard.py, test_agent_ui.py, secret_scan.py, export_excel.py
dashboard/   index.html (built – edit the template, not this file)
docs/        agent_note.md (phase 3), model_note.md (phase 2), one_page_note.md (phase 1), agent_eval_results.md, demo_script.md, screenshots/
truth/       hidden generator truth – local only, git-ignored, never read by models or the agent
```

## Screenshots
- **Dashboard pages** (`docs/screenshots/`): `1_overview`, `2_catchment`, `3_fairness`, `3b_fairness_rule_view`, `4_segments`, `5_model`, `6_dealers`, `7_method`, `8_dealer_detail_emperor`, `9_dealer_detail_overtargeted`.
- **Agent with the real model** (`docs/screenshots/phase3/live/`): `1_panel_open`, `2_answer_with_sources` (Sources line + "How I got this"), `3_dealer_detail_from_chat`, `4_out_of_scope`, `5_offline_file` (offline copy).

## Configuration and notes
- **Theme:** PANTONE 13-2120 TN *Cotton Candy* (#FFA9D6 fill with dark plum text; a deeper rose #C2366F for text and lines). The phase 3 brief asked for the dark-red phase 1 colours, but Cotton Candy was chosen later and kept. `python scripts/build_dashboard.py --theme darkred` builds the dark-red version.
- **Flag band and segments:** the band comes from the cost constants in `train_model.py`; the segment count from `BUSINESS_K` / `SIL_TIE` in `segment.py`.
- **Streamlit:** `streamlit_app.py` is from an earlier deployment and is superseded by Render. `requirements.txt` is now the pinned server runtime and no longer lists `streamlit`.
- **Old Anaconda installs:** `segment.py` carries a guarded workaround for an old `threadpoolctl` bug.
