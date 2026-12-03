# 5-minute demo script (phase 2)

**Setup:** open `dashboard/index.html` full-screen (1366×768 works). Start on **Overview** and click **Reset filters**.

## 0:00 – 0:30 · Framing
- "In phase 1 the potential of an area was a hand-weighted index. In phase 2 a model learns what each catchment sells at average dealer quality. That is the **model potential**. Clustering then puts dealers into **segments** of similar catchments, so we compare like with like."
- "Everything is checked on dealers the model never saw."

## 0:30 – 1:30 · Overview: needs attention, model vs rule
1. The new KPI cards:
   - **Target vs model potential**: about −2%, so the portfolio is set roughly at potential.
   - **Over-targeted: 22 model · 16 rule.**
   - **Under-targeted: 23 model · 38 rule.**
   - **31 dealers where model and rule disagree.**
2. The **Best dealer** strip: EMPEROR Sarp Sergin Ünal, 188% attainment and 1.92× its model potential with a fair target (1.02×). Its success is real performance, not a soft target.
3. *Needs attention* is ranked by |target − model potential|. Point at the Model and Rule columns side by side, and at rows where they disagree.

## 1:30 – 2:15 · Target fairness
4. Show the ranking chart in **Model view** (band ±25%), then click **Phase 1 rule view**. The rule calls many more dealers under-targeted, because its fixed weights can't see income × category effects, housing lags or climate.
5. Show the scatter: dots above the upper dashed line are asked for more than the catchment supports.

## 2:15 – 3:15 · Segments
6. Walk through the five cards (Affluent urban core, Growing suburbs, Crowded competitive centres, Large-family heartland, Small-town low density). Each has a size, value, median gap and **one action**, for example "Growing suburbs: raise targets with the housing pipeline".
7. Elbow and silhouette: k=4 and k=5 are tied on silhouette, and k=5 is at the elbow and splits competitive centres from affluent cores, so we chose 5.
8. Click the **Growing suburbs** card. Every page now filters to that segment. Show the KPIs changing, then reset.

## 3:15 – 4:15 · Model page (held-out)
9. The table: on 24 unseen dealers × 6 months, the model beats both baselines (dealer WAPE 23.9% vs 26.4% and 31.6%; row R² 0.91 vs 0.76).
10. Predicted vs actual: the dots above the line are strong dealers. The top-misses table explains them as dealer execution that the catchment can't show.
11. Drivers and partial dependence: income lifts sales, and AC jumps above 24°C.
12. **Flag cost curve:** each flag costs ₺20k of review, a missed over-target ₺150k, a missed under-target ₺60k. The band with the lowest expected cost is ±25%, not an arbitrary 0.5 cut-off.

## 4:15 – 5:00 · EMPEROR detail and close
13. Go to **Dealers**, search `EMPEROR` and click the row.
    - **Target vs model potential vs actual:** ₺656M vs ₺641M vs ₺1.23 Mr.
    - **"Above potential: +92%"**
    - **Catchment vs segment average:** 1.8× the households.
    - **Peers within segment:** #2 by sales per household.
    - The 24-month chart shows actual well above the potential line.
14. Close: "The model flags match the designed mis-targeting for 91% of dealers, against 75% for the phase 1 rule. The limits: dummy data, potential is not a forecast, dealer quality is invisible, and the model must be refit when TÜİK data updates."
