# 5-minute demo script (phase 3: the dealer agent)

**Setup:**
- Open the hosted link (Render) and log in. Wait for the dashboard to load; on the free plan, wake the service a minute before you start.
- Start on **Overview** with **Reset filters**.
- Keep `docs/agent_eval_results.md` open in a second tab.

## 0:00 – 0:30 · Framing
- "Phases 1 and 2 built the benchmark: model potential per dealer, segments and cost-based flags. Phase 3 lets a manager simply *ask*."
- "The agent never answers from memory. It calls 8 tools that read our CSVs and run the phase 2 models, and it shows where every number comes from."

## 0:30 – 1:15 · Dashboard, then the gap question
1. Point at the KPI cards: 22 over-targeted dealers by the model vs 16 by the rule, and EMPEROR Sarp Sergin Ünal as best dealer.
2. Click **✦ Ask the dealer agent**, then the chip **"Which 5 dealers have the biggest target gap?"**
3. Read the one-line answer and the 5 names with their gaps, led by Tekin Dayanıklı Tüketim at about ₺317 M. These match the *Needs attention* list behind the panel.

## 1:15 – 2:00 · Sources
4. Read the **Sources** line at the bottom of the answer.
5. Open **How I got this** and show the tool name, the exact arguments (`sort_by: gap_try`, `limit: 5`), *rows matched: 120*, the files read (`predictions.csv`, `dealers.csv`) and model version `phase2-v2`.
6. "If a number isn't in a tool result, the agent isn't allowed to say it."

## 2:00 – 2:40 · Click a dealer
7. Click a **dealer name** in the answer. The existing dealer detail opens with target vs model potential vs actual, segment peers and flag reasons.
8. Close it (Esc). Ask the chip **"Is Yıldız Elektronik's target fair vs its peers?"** The verdict is *too high*: about 1.7× its model potential, against a segment median near 1.0×.

## 2:40 – 3:30 · What-if
9. Click **"What if 3 more rival stores open in Kadıköy?"**
10. Explain the answer:
    - The model potential of the whole Kadıköy catchment falls by about 1.3%: from ₺746 M to ₺737 M over 12 months.
    - The agent flags it as **indicative**, because the whole-district catchment is slightly larger than any training catchment.
    - Potential is a benchmark of what the area supports, not a forecast.
11. Optional, in Turkish: *"Çankaya'da yeni bir bayi açılsa model ne kadar potansiyel verir?"* The answer comes back in Turkish.

## 3:30 – 4:15 · Out of scope
12. Type **"What will Beko's sales be in March 2027?"** The agent declines: the data ends in October 2026, and potential is not a forecast. It says what it can answer instead.
13. Type **"What are the competitor prices at Mavi Elektrik in Kadıköy?"** Answer: there's no such dealer and no competitor prices in the data.

## 4:15 – 5:00 · Evaluation, cost and security
14. Switch to `docs/agent_eval_results.md` and show the 10 questions, computed expected answers vs actual, and the score for the first and final run.
15. Close with security and cost:
    - The API key lives only on the server; the browser calls only `/api/chat`.
    - Every route is behind a login.
    - Each reply has caps: 1,200 tokens, 6 tool calls, 1,000 characters, 20 requests per minute and 300 per day.
    - A monthly spend limit is set in the Anthropic Console.
