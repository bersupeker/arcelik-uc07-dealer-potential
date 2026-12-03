# Use case 07, phase 2: model potential and catchment segments

**What we predict and why it matters.** For each dealer we predict what its catchment should sell at average dealer quality. This is the dealer's **model potential**, and it replaces the hand-set phase 1 weights. Targets and bonuses are only fair if they are set against what the area can actually support. A target far above potential demotivates a dealer and can cause churn. A target far below it pays bonuses for nothing. Potential is a benchmark for fair targets, not a sales forecast.

**Features.** All describe the catchment or the calendar:
- catchment households (log; also used as an exposure offset), income index, rival stores per 10k households, household size, urban flag
- new homes per 1,000 households: trailing 12 months, and the average of the previous 1–3 months
- province temperature, month of year, category

**Dropped columns**, because they are only known after the outcome, identify the dealer, or would copy the target: dealer_id/name, target_try (potential would copy the target), units, attainment, peer index, sales per household, phase 1 flags, potential index and fair target, tier, store m² (used only to split the catchment), sales rep, dealer type, brand.

**Split, set aside first and used once.** The grain is dealer × month × category, and the target is log1p(sales ÷ CPI).
- **Test:** the last 6 months (May–Oct 2026) of a random 20% of dealers (24), held out entirely.
- **Train:** the first 18 months of the other 96 dealers.
- **Why hold out whole dealers:** catchment features are unique per dealer, so testing on later months of the same dealers would let the model memorise each dealer's quality.
- **Model choice:** Ridge vs HistGradientBoosting, chosen by forward-chaining, dealer-grouped CV inside training (15 folds). The winner was HGB (depth 5, min_samples_leaf 150), selected on row-level log MAE.
- **One-time test:** a lock file is written when the test set is opened.

| Held-out test (24 unseen dealers × 6 months) | Row MAE (log) | Row R² | Dealer WAPE | Dealer R² | Within ±15% |
|---|---|---|---|---|---|
| **Model (HGB)** | **0.229** | **0.905** | **23.9%** | **0.708** | 46% |
| (a) Phase 1 rule: region sales × index share | 0.345 | 0.763 | 26.4% | 0.688 | 46% |
| (b) Peer average: province sales/household × households | 0.370 | 0.744 | 31.6% | 0.567 | 13% |

The model beats both baselines on every metric except "within ±15%", where it ties baseline (a). The model under-predicts the test portfolio by 20% (median dealer +6%). Most of that comes from two or three exceptional dealers: one of them, D008, sells +81% above its potential. This is dealer quality the catchment cannot show, and we did not tune on it.

**Main drivers** (permutation importance): category, catchment size, income, temperature, rival density. All 9 built-in relationships are found in the right direction:

| Relationship | Result |
|---|---|
| Households, elasticity 0.9 | PASS: model sees 0.86 |
| Income, stronger for Dishwasher/AC/TV | PASS |
| New housing (1–3 month lag) lifts white goods only | PASS |
| Rival density lowers sales | PASS on direction; the diminishing shape is not resolved |
| Larger households lift washers and fridges | PASS, but the effect is weak |
| AC rises above 24°C | PASS |
| TV peaks in Nov/Dec | PASS |
| Gaps reflect unobserved dealer quality | PASS: residual vs hidden quality r = 0.94 |
| Targets don't drive sales | PASS: r = −0.03 |

**Segments** (k-means on 6 standardised catchment features). Silhouette is 0.459 at k=4 and 0.454 at k=5; k=5 is at the elbow and separates competitive centres from affluent cores, so we chose **k = 5**. The segments match the hidden archetypes with adjusted Rand index **0.98** (shown in the docs only). Segments replace province + tier as the peer group.

| Segment | Dealers | One action |
|---|---|---|
| Affluent urban core | 24 | Shift targets toward premium mix (built-in dishwashers, AC, large TVs) |
| Growing suburbs | 27 | Raise targets with the housing pipeline; built-in kitchen bundles |
| Crowded competitive centres | 33 | Hold volume; fund price-match and service promotions |
| Large-family heartland | 26 | Large-capacity washers/fridges + instalment financing |
| Small-town low density | 10 | Lower volume targets toward potential; reward coverage |

**Flag band from costs, not 0.5.** A dealer is flagged when target ÷ potential falls outside 1 ± band. The assumed costs are:
- ₺20k for every flag (area-manager review)
- ₺150k for a missed over-target (demotivation, lost bonus trust, churn)
- ₺60k for a missed under-target (overpaid bonuses)

We assumed 15% of targets are set too high and 15% too low, and used the test-set dealer error distribution (sd 0.26). Expected cost per dealer is lowest at **±25%** (₺16.4k vs ₺19.6k at ±5%). The band is sensitive to the review cost: ₺10k gives ±12%, ₺50k gives ±40%. Result: 22 dealers over-targeted and 23 under-targeted. The model flags match the designed mis-targeting for **91%** of dealers, against 75% for the phase 1 rule; model and rule disagree on 31 dealers. EMPEROR Sarp Sergin Ünal stays #1: target 1.02× potential, actual 1.92× potential, no flags.

**Limits.**
- Dummy data: the relationships are built in, so finding them shows the method works, not a fact about Arçelik.
- Potential ≠ forecast.
- Dealer quality is invisible to the model.
- Catchment is static and must be refit when TÜİK data updates.
- 24 test dealers make the metrics noisy.
- **Disclosure:** the scripts were developed iteratively, and test metrics were visible during development runs. Design changes (selection metric, per-household offset, wider within-archetype spread in the generator) were driven by CV and the relationship checks, not by test scores. The final run follows the protocol exactly: split → select → one evaluation.
