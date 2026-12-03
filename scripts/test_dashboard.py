"""
test_dashboard.py - headless browser check of dashboard/index.html (Playwright).

Checks: no console errors, every filter (incl. segment) changes the KPIs, the dealer table
sorts and searches, the click-through opens the EMPEROR dealer detail, the Segments and
Model pages render, the fairness toggle works; saves screenshots of every page into
docs/screenshots/.

Run:  python scripts/test_dashboard.py      (needs `pip install playwright`;
      uses the installed Google Chrome, or run `playwright install chromium`)
"""
import os
import sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "file://" + os.path.join(ROOT, "dashboard", "index.html")
SHOTS = os.path.join(ROOT, "docs", "screenshots")
os.makedirs(SHOTS, exist_ok=True)
for f in os.listdir(SHOTS):
    if f.endswith(".png"):
        os.remove(os.path.join(SHOTS, f))
EMPEROR = "EMPEROR Sarp Sergin Ünal"
PAGES = ["overview", "catchment", "fairness", "segments", "model", "dealers", "method"]
results = []


def check(cond, msg):
    results.append(bool(cond))
    print(("  PASS  " if cond else "  FAIL  ") + msg)


def num(s):
    return float(s.replace("₺", "").replace("%", "").replace("×", "").replace(".", "").replace(",", ".").replace("−", "-").strip() or "nan")


with sync_playwright() as p:
    try:
        browser = p.chromium.launch(channel="chrome")
    except Exception:
        browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1366, "height": 768}, device_scale_factor=1.5)
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    page.wait_for_selector("#kpi-sales")
    kpis = lambda: page.inner_text("#kpis")

    print("== Filters change the KPIs")
    tests = [("#f-province", "Ankara"), ("#f-district", "IST12"), ("#f-segment", "S2"), ("#f-type", "Multi-brand"),
             ("#f-tier", "C"), ("#f-brand", "Beko"), ("#f-cat", "Air conditioner"), ("#f-from", "18"), ("#f-to", "20"),
             ("#f-flag", "mover"), ("#f-flag", "disagree")]
    for sel, val in tests:
        page.click("#reset")
        before = kpis()
        page.select_option(sel, val)
        check(before != kpis(), f"{sel} = {val} changes KPIs")
    page.click("#reset")
    check(page.input_value("#f-from") == "12" and page.input_value("#f-segment") == "", "Reset restores defaults")
    check("model" in page.inner_text("#kpi-over") and page.locator("#kpi-tvp").count() == 1 and page.locator("#kpi-disagree").count() == 1,
          "new KPI cards (target vs model potential, disagree) present")
    check(page.inner_text("#best-name") == EMPEROR, "Overview best-dealer strip shows EMPEROR")
    hdr = page.inner_text("#tbl-attn thead")
    check(all(w in hdr.upper() for w in ("SEGMENT", "MODEL POT.", "GAP %", "MODEL", "RULE")), "Needs-attention list has model vs rule columns")

    print("== Pages render + screenshots")
    for i, name in enumerate(PAGES, 1):
        page.click(f"#tabs button[data-page='{name}']")
        page.wait_for_timeout(300)
        page.screenshot(path=os.path.join(SHOTS, f"{i}_{name}.png"), full_page=True)
    page.click("#tabs button[data-page='segments']")
    check(page.locator(".segcard").count() >= 4, f"Segments page: {page.locator('.segcard').count()} segment cards")
    check(page.locator("#ch-elbow svg path").count() >= 1 and page.locator("#ch-sil svg circle").count() == 9, "elbow + silhouette charts drawn")
    check(page.locator("#ch-seggap svg circle").count() == 120, "gap-% strip chart shows all 120 dealers")
    page.locator(".segcard").first.click()
    check(page.input_value("#f-segment") == "S1", "clicking a segment card sets the segment filter")
    page.click("#reset")
    page.click("#tabs button[data-page='model']")
    check("held-out" in page.inner_text("#page-model").lower(), "Model page labelled held-out")
    check(page.locator("#tbl-metrics tbody tr").count() == 3, "model vs 2 baselines table")
    check(page.locator("#ch-pva svg circle").count() == 24, "predicted-vs-actual shows the 24 test dealers")
    check(page.locator("#pd-grid svg").count() == 4 and page.locator("#ch-cost svg path").count() >= 4, "PD charts + cost curve drawn")
    check(page.locator("#tbl-misses tbody tr").count() == 10, "top-10 misses table")
    import json
    mj = json.load(open(os.path.join(ROOT, "models", "metrics.json"), encoding="utf-8"))["test"]["model"]
    cells = page.eval_on_selector_all("#tbl-metrics tbody tr:first-child td", "els => els.map(e => e.textContent)")
    check(abs(num(cells[1]) - mj["row_MAE_log"]) < 0.0006 and abs(num(cells[3]) / 100 - mj["WAPE"]) < 0.0006,
          f"unfiltered Model table reproduces metrics.json (row MAE {cells[1]}, WAPE {cells[3]})")
    print("== Model page follows filters")
    for sel, val in [("#f-province", "İstanbul"), ("#f-segment", "S2"), ("#f-tier", "A"), ("#f-type", "Exclusive"),
                     ("#f-cat", "Air conditioner"), ("#f-brand", "Beko"), ("#f-from", "21"), ("#f-flag", "mover")]:
        page.click("#reset")
        before = page.inner_text("#tbl-metrics") + page.inner_text("#tbl-misses")
        page.select_option(sel, val)
        check(before != page.inner_text("#tbl-metrics") + page.inner_text("#tbl-misses"), f"Model page: {sel} = {val} changes the held-out results")
    page.click("#reset")
    page.select_option("#f-to", "10")
    check("No held-out rows" in page.inner_text("#tbl-metrics"), "period without test months shows a clear message")
    page.click("#reset")
    page.click("#tabs button[data-page='fairness']")
    t_model = page.inner_text("#rank-title")
    page.click("#view-rule")
    check(t_model != page.inner_text("#rank-title"), "fairness toggle switches model ↔ phase 1 rule view")
    page.screenshot(path=os.path.join(SHOTS, "3b_fairness_rule_view.png"), full_page=True)
    page.click("#view-model")
    check(page.locator("#ch-fscatter svg circle").count() == 120, "model potential vs target scatter")

    print("== Dealer table")
    page.click("#tabs button[data-page='dealers']")
    first = lambda: page.inner_text("#dealer-table tbody tr:first-child td:first-child")
    check(EMPEROR in first(), f"default sort (actual desc, last 12 months): first row = {first()!r}")
    page.select_option("#f-from", "0")
    check(EMPEROR in first(), "full 24 months, sorted by actual: EMPEROR first")
    hdr = page.inner_text("#dealer-table thead").upper()
    check(all(w in hdr for w in ("MODEL POT.", "GAP", "GAP %", "SEGMENT", "MODEL FLAG", "RULE FLAG", "AGREE")), "dealer table has the new model columns")
    page.click("#dealer-table th[data-key='mgapPct']")
    vals = [num(v) for v in page.eval_on_selector_all("#dealer-table tbody tr td:nth-child(10)", "els => els.map(e => e.textContent)")]
    check(vals == sorted(vals, reverse=True) and len(vals) == 120, "sort by gap % works (descending)")
    page.click("#dealer-table th[data-key='mgapPct']")
    vals = [num(v) for v in page.eval_on_selector_all("#dealer-table tbody tr td:nth-child(10)", "els => els.map(e => e.textContent)")]
    check(vals == sorted(vals), "second click reverses sort (ascending)")
    page.click("#dealer-table th[data-key='A']")
    page.fill("#dealer-search", "kadıköy")
    check(page.locator("#dealer-table tbody tr").count() == 2, "search 'kadıköy' returns 2 dealers")
    page.fill("#dealer-search", "suburb")
    check(page.locator("#dealer-table tbody tr").count() >= 10, "search by segment name works")
    page.fill("#dealer-search", "EMPEROR")
    check(page.locator("#dealer-table tbody tr").count() == 1, "search 'EMPEROR' returns 1 dealer")

    print("== Click-through (EMPEROR)")
    page.click("#reset")
    page.fill("#dealer-search", "EMPEROR")
    page.click("#dealer-table tbody tr:first-child")
    page.wait_for_selector("#modal.open")
    check(page.inner_text("#detail-name") == EMPEROR, "detail opens with EMPEROR name")
    reasons = page.inner_text("#detail-reasons")
    check("No flags" in reasons and "Above potential" in reasons, "EMPEROR: no flags, and shown above model potential")
    check(page.locator("#ch-detail svg path").count() >= 3 and page.locator("#ch-mix svg rect").count() >= 14, "detail charts (incl. potential line) rendered")
    check("PEERS WITHIN SEGMENT" in page.inner_text("#dlg").upper() and "SEGMENT AVG" in page.inner_text("#dlg").upper(), "segment profile + peers within segment shown")
    page.screenshot(path=os.path.join(SHOTS, "8_dealer_detail_emperor.png"), full_page=True)
    page.keyboard.press("Escape")
    check(not page.locator("#modal.open").count(), "Escape closes detail")

    page.fill("#dealer-search", "")
    page.click("#reset")
    page.select_option("#f-flag", "mover")
    page.click("#dealer-table tbody tr:first-child")
    page.wait_for_selector("#modal.open")
    check("model potential" in page.inner_text("#detail-reasons"), "over-targeted (model) dealer shows reason text")
    page.screenshot(path=os.path.join(SHOTS, "9_dealer_detail_overtargeted.png"), full_page=True)
    page.keyboard.press("Escape")

    check(not errors, f"no console errors ({len(errors)})")
    for e in errors:
        print("     ", e)
    browser.close()

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
