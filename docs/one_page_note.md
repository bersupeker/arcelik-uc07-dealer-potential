# Use case 07, phase 1: dealer potential & fair targets (descriptive)

*Phase 1 hand-in, kept for reference. Phase 2 (`model_note.md`) replaces the hand-set potential weights with a model and the province + tier peers with catchment segments. The phase 1 views remain in the dashboard for comparison.*

**Question:** is each dealer's sales target in line with the potential of its catchment (district)? The analysis is descriptive only, using documented formulas and rule-based thresholds.

## What each page answers
1. **Overview:** How are we doing? Sales, attainment, sales per household and the share of dealers on target vs the previous period, plus the dealers furthest from a fair target.
2. **Catchment & potential:** Where is demand, and are targets proportional to it?
3. **Target fairness:** Which dealers are over- or under-targeted, and where?
4. **Dealers:** Full sortable and searchable list, with a detail view and the reason for each flag.
5. **Methodology:** Formulas, weights, thresholds, sources and assumptions.

## Data
- **Sources:** The district structure follows TÜİK (62 real ilçe in 8 provinces, NUTS-1 regions). Population is approximate. The income index is modelled on SEGE, and new housing on TÜİK permits. Dealers and sales are fictional.
- **Size:** 120 dealers, 62 districts, 24 months (Nov 2024 – Oct 2026), 2 brands × 7 categories, 40,320 sales rows.
- **Key assumptions:** Dealers in a district split its catchment by store m² share. Nominal TRY growth is ≈2.6%/month, then 2.0%/month. Seasonality: AC in summer, TV in Nov/Dec. Targets are set annually. About 15% of targets were set deliberately too high and 15% too low. Sales follow potential × dealer quality × noise, never the target.

## Potential index (0–100) and fair target
`PI = 100 × (0.40·n(households) + 0.30·n(income) + 0.20·n(new housing) + 0.10·(1 − n(rival density)))`, where n() is a min-max normalisation across dealers.

**Why these weights:** households set the size of demand, income drives spend and premium mix, new homes trigger full appliance sets, and rivals take a share of wallet.

**Formulas:** `Fair target = region Σ target × PI ÷ region Σ PI` (NUTS-1). `Ratio = target ÷ fair`. `Attainment = actual ÷ target`. `Peer index = sales per household ÷ median(province + tier) × 100`.

## Flag thresholds
| Flag | Rule |
|---|---|
| Over-targeted | target ÷ fair target > 1.25 |
| Under-targeted | target ÷ fair target < 0.80 |
| Chronic miss | attainment < 85% in ≥ 3 of the last 6 months |
| Under-penetrated area | peer index < 70 (phase 2: segment peers) |
| Outperformer on soft target | attainment > 115% AND under-targeted |

**Result on the phase 2 data (last 12 months):** the rule flags 16 dealers as over-targeted and 38 as under-targeted. It matches the designed mis-targeting for 75% of dealers, against 91% for the phase 2 model. The rule's fixed weights cannot see income × category effects, housing lags or climate. *EMPEROR Sarp Sergin Ünal* (Kadıköy, tier A) is #1 with no flags.

## Limitations
Dummy data, so the findings illustrate the method. The weights are judgement, not estimated. The fair target only re-shares the region's own total. Peer groups can be small. No causal claims, no forecasting.
