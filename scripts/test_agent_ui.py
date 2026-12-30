"""
test_agent_ui.py - headless browser check of the phase 3 chat panel (Playwright).

Starts the real FastAPI server with the scripted test double (AGENT_FAKE_LLM=1, no API calls,
no spend) and checks: login works / is required, the panel opens, a suggested question gets
an answer with a Sources line and a "How I got this" box, a dealer name in the answer opens
the dealer detail, no console errors; and that the file:// dashboard says "Agent offline".
Screenshots -> docs/screenshots/phase3/.

Run:  python scripts/test_agent_ui.py   (needs the project .venv for the server + Playwright here)
"""
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "agent_eval"))
DECLINE = ["not in the data", "not in the dataset", "isn't in the data", "outside the data", "outside the dataset",
           "cannot forecast", "can't forecast", "don't make forecasts", "do not make forecasts", "no forecast", "verilerde yok"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "docs", "screenshots", "phase3")
os.makedirs(SHOTS, exist_ok=True)
PORT, USER, PW = 8765, "grader", "ui-test-pw"
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")
results = []


def check(cond, msg):
    results.append(bool(cond))
    print(("  PASS  " if cond else "  FAIL  ") + msg)


LIVE = "--live" in sys.argv          # --live: real Claude via the key in .env (costs a few cents); default: test double
env = dict(os.environ, APP_USERNAME=USER, APP_PASSWORD=PW, LOG_DIR=os.path.join(ROOT, "logs", "ui_test"))
if LIVE:
    SHOTS = os.path.join(SHOTS, "live")
    os.makedirs(SHOTS, exist_ok=True)
else:
    env["AGENT_FAKE_LLM"] = "1"
    env.pop("ANTHROPIC_API_KEY", None)
srv = subprocess.Popen([VENV_PY, "-m", "uvicorn", "agent.server:app", "--port", str(PORT), "--log-level", "warning"],
                       cwd=ROOT, env=env)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=3)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    check(code == 401, f"dashboard without login -> {code}")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/chat", data=b'{"message":"hi"}', headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=3)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    check(code == 401, f"/api/chat without login -> {code}")

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1366, "height": 768}, device_scale_factor=1.5,
                                  http_credentials={"username": USER, "password": PW})
        page = ctx.new_page()
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{PORT}/")
        page.wait_for_selector("#kpi-sales")
        check(True, "dashboard loads with login")
        page.click("#agent-open")
        page.wait_for_selector("#agent.open")
        check(page.locator("#ag-chips button").count() == 4, "panel open with 4 suggested questions")
        page.screenshot(path=os.path.join(SHOTS, "1_panel_open.png"))
        page.locator("#ag-chips button").first.click()
        page.wait_for_selector(".ag-msg.bot", timeout=120000)
        bot = page.locator(".ag-msg.bot").last
        check("Sources:" in bot.inner_text(), "answer has a Sources line")
        check(bot.locator("details.ag-how").count() == 1, "answer has a 'How I got this' box")
        bot.locator("details.ag-how summary").click()
        check("rank_dealers" in bot.inner_text() and "rows matched: 120" in bot.inner_text(), "box lists the tool call, arguments and rows matched")
        page.screenshot(path=os.path.join(SHOTS, "2_answer_with_sources.png"))
        links = bot.locator("a.dealer")
        check(links.count() >= 5, f"dealer names are clickable ({links.count()} links)")
        name = links.first.inner_text()
        links.first.click()
        page.wait_for_selector("#modal.open")
        check(page.inner_text("#detail-name") == name, f"clicking '{name}' opens its dealer detail")
        page.screenshot(path=os.path.join(SHOTS, "3_dealer_detail_from_chat.png"))
        page.keyboard.press("Escape")
        page.fill("#ag-input", "What will Beko's sales be in March 2027?")
        page.click("#ag-send")
        page.wait_for_function("document.querySelectorAll('.ag-msg.bot').length >= 2", timeout=120000)
        last = page.locator(".ag-msg.bot").last.inner_text().lower()
        check(any(k in last for k in DECLINE) or "sources: none" in last, "out-of-scope question is declined")
        page.screenshot(path=os.path.join(SHOTS, "4_out_of_scope.png"))
        check(not errors, f"no console errors ({len(errors)})")
        for e in errors:
            print("     ", e)

        off = browser.new_page(viewport={"width": 1366, "height": 768}, device_scale_factor=1.5)
        oerr = []
        off.on("pageerror", lambda e: oerr.append(str(e)))
        off.goto("file://" + os.path.join(ROOT, "dashboard", "index.html"))
        off.wait_for_selector("#kpi-sales")
        off.click("#agent-open")
        off.wait_for_selector("#ag-off")
        check("Agent offline – open the hosted link" in off.inner_text("#ag-off") and off.locator("#ag-input").is_disabled(),
              "file:// copy shows 'Agent offline – open the hosted link' and disables input")
        off.screenshot(path=os.path.join(SHOTS, "5_offline_file.png"))
        check(not oerr, "no page errors in the offline copy")
        browser.close()
finally:
    srv.terminate()
    srv.wait(timeout=10)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
