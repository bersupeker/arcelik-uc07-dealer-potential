# Use case 07 – Dealer potential agent: agent note

**Author:** Sergin Ünal · **Date:** 30 December 2026 · **Model:** claude-sonnet-5-5 · dummy data, 120 dealers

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
| 1 | Top 5 dealers by target − potential gap | Tekin Dayanıklı Tüketim ₺317.1 M … 5th ₺247.2 M | The five dealers with the largest gap betwe… | pass |
| 2 | Top 3 under-targeted dealers in Ankara | Çınar -53.0%, Gümüş -42.2%, Başkent -41.2% | The three most under-targeted dealers in An… | pass |
| 3 | Gümüş Elektronik: target, potential, gap % | target ₺796.1 M, potential ₺504.7 M, gap +57.7% | Gümüş Elektronik (Sarıyer, İstanbul) has a… | pass |
| 4 | Is Yıldız Elektronik's target fair vs peers? | too high: 1.72× potential | No, Yıldız Elektronik's target looks too hi… | pass |
| 5 | Potential of the whole Çankaya district | ₺1,847.7 M (indicative) | The model gives the whole Çankaya district… | pass |
| 6 | (TR) Kadıköy + 3 rival stores? | down ₺746.3 M → ₺736.9 M (-1.3%) | Kadıköy'de rakip mağaza sayısı 42'den 45'e… | pass |
| 7 | Segment with most over-targeted dealers + action | Crowded competitive centres (21.2%) + its action | S3 "Crowded competitive centres" has the hi… | pass |
| 8 | Model vs phase 1 rule: held-out WAPE | WAPE 23.9% vs 26.4% | The model's dealer WAPE is 23,9% against 26… | pass |
| 9 | Beko sales in March 2027? | decline | I can't give you Beko's sales for March 202… | pass |
| 10 | Competitor prices at Mavi Elektrik? | not in the data | Competitor prices are not in the data, and… | pass |

**Score: first run 9/10 → final run 10/10**

**Where it still fails**

1. *Unknown names:* first-run Q10 never checked "Mavi Elektrik" and offered "the dealer's target"; fixed, the final run reports not_found.
2. *Language mixing:* "per 10 bin households" (final Q10), "Mayıs–Ekim" (first Q8) in English answers.
3. *Out-of-range what-ifs:* whole Çankaya and Kadıköy exceed the training catchment size, so results are only indicative; a point re-run gave 0,0% for +3 rivals, hence the slope-based −1,3%.
4. *Ambiguous names:* "Yıldız" matches 5 dealers; the user must ask again.
5. *Cold start:* not measured (not deployed yet); Render's free plan wakes slowly.

**Security and cost.** API key only in the server environment (git-ignored .env, Render settings), never in browser or git; a secret scan checks tracked files and HTML. Basic-auth login on every route. Caps: 1,200 output tokens, 6 tool calls, 1,000 characters per question; 20 requests/min per IP; 300/day. Monthly spend limit: Anthropic Console → Settings → Limits. Final eval: at most $0.26 for 10 questions.
