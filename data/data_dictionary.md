# Data dictionary

All tables are produced by `scripts/generate_data.py` (fixed seed `20241101`), except `predictions.csv` and `split.json` (phase 2 pipeline). Encoding is UTF-8 with BOM (so Excel shows Turkish characters correctly), comma-separated. **Everything is dummy data** made for a course assignment. The district *structure* (names, provinces, NUTS-1 regions) follows TÜİK, and the magnitudes are calibrated to Turkey, but none of the figures are official statistics.

## districts.csv: one row per district (62 rows)

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| district_id | string | – | Key, province code + sequence (e.g. `IST12`) | Generated |
| province | string | – | İstanbul, Ankara, İzmir, Bursa, Antalya, Konya, Adana, Gaziantep | TÜİK structure |
| district | string | – | District (ilçe) name, real names | TÜİK structure |
| region | string | – | NUTS-1 (İBBS Düzey 1) region, e.g. `TR1 İstanbul`; the "region" in the phase 1 fair-target formula | TÜİK İBBS |
| population | integer | persons | Resident population | Approx. order of magnitude of TÜİK ADNKS 2023, jittered ±3%. **Dummy** |
| households | integer | households | population ÷ household size | Derived. **Dummy** |
| avg_household_size | float | persons/household | Drawn from the district's hidden archetype + province offset (Gaziantep +0.3) | Modelled on the TÜİK pattern |
| income_index | integer | index, 100 = TR average | Income / development proxy (TÜİK publishes no district income) | Modelled on SEGE district ranking; drawn from archetype + province offset |
| new_housing_units_12m | integer | dwellings | Sum of `district_monthly_housing.csv` over Nov 2025 – Oct 2026 | Modelled on TÜİK house sales / occupancy permits |
| rival_stores | integer | stores | Competitor white-goods stores (≈ archetype rival density × households ÷ 10k) | **Dummy** |
| urban_flag | 0/1 | – | 1 = metropolitan district, 0 = small town | Archetype |

## dealers.csv: one row per dealer (120 rows)

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| dealer_id | string | – | Key `D001`–`D120` | Generated |
| dealer_name | string | – | Fictional store name. The easter-egg dealer is `EMPEROR Sarp Sergin Ünal` (D029, Kadıköy) | Fictional |
| district_id | string | – | FK → districts.csv | Generated |
| province | string | – | Province of the district | Generated |
| dealer_type | string | – | `Exclusive` or `Multi-brand` | ~65% / 35% |
| tier | string | – | A ≥ 600 m², B 300–599 m², C < 300 m² | From store_sqm |
| store_sqm | integer | m² | Sales floor; used to split the district catchment | Generated |
| opening_year | integer | year | Store opening year | Generated |
| sales_rep | string | – | Responsible (fictional) sales rep | Fictional |

**Catchment split.** 24 districts have 1 dealer, 22 have 2, 12 have 3 and 4 have 4. Each dealer gets `store_sqm ÷ Σ store_sqm in district` of the district's households, population and new housing. Rival density (rival stores per 10k households) is shared by all dealers in a district.

## monthly_sales.csv: dealer × month × brand × category (40,320 rows)

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| month | string | YYYY-MM | 2024-11 … 2026-10 | – |
| dealer_id | string | – | FK → dealers.csv | – |
| brand | string | – | `Arçelik`, `Beko` | – |
| category | string | – | Refrigerator, Washing machine, Dishwasher, Oven/Cooker, TV, Air conditioner, Small appliances | – |
| target_try | integer | TRY, nominal | Monthly target: annual (Nov–Oct) planner potential × misalignment factor, phased with climate-normal seasonality and *planned* inflation (2.2%/m, then 1.9%/m) | **Dummy**, deliberately imperfect |
| actual_try | integer | TRY, nominal | Monthly sales = real sales × CPI ÷ 100 (see built-in relationships) | **Dummy** |
| units | integer | units | actual ÷ average ticket (category price × brand factor × CPI) | Derived |

## province_monthly_weather.csv: province × month (192 rows), new in phase 2

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| province | string | – | One of the 8 provinces | – |
| month | string | YYYY-MM | 2024-11 … 2026-10 | – |
| avg_temp_c | float | °C | Monthly mean temperature: rounded long-term normals (Antalya/Adana hottest, Konya/Ankara coldest) + 1.2°C summer-2025 anomaly + noise (sd 0.6) | Modelled on MGM climate normals. **Dummy** |

## price_index.csv: month (24 rows), new in phase 2

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| month | string | YYYY-MM | 2024-11 … 2026-10 | – |
| cpi_index | float | index, Nov 2024 = 100 | Consumer price index for deflating: ≈ +2.6%/month in year 1 and +2.0%/month in year 2 | Modelled on TÜİK CPI. **Dummy** |

## district_monthly_housing.csv: district × month (2,232 rows), new in phase 2

| Column | Type | Unit | Description | Source / assumption |
|---|---|---|---|---|
| district_id | string | – | FK → districts.csv | – |
| month | string | YYYY-MM | 2023-11 … 2026-10 (one extra year so that 12-month and 1–3-month lags exist) | – |
| new_housing_units | integer | dwellings | New dwellings completed / permitted = households × 1.1% × archetype growth ÷ 12 × December peak × 18-month construction wave × noise | Modelled on TÜİK permits. **Dummy** |

## predictions.csv: one row per dealer (120 rows), phase 2 output

Written by `train_model.py` and completed by `segment.py`. Values cover the **last 12 months (Nov 2025 – Oct 2026)**.

| Column | Type | Unit | Description |
|---|---|---|---|
| dealer_id | string | – | FK → dealers.csv |
| model_potential_12m_try | float | TRY | Cross-fitted model potential (from a model that never saw this dealer) |
| target_12m_try | integer | TRY | Σ target |
| actual_12m_try | integer | TRY | Σ actual |
| gap_try | float | TRY | target − model potential |
| gap_pct | float | ratio | target ÷ model potential − 1 |
| phase1_fair_target_12m_try | float | TRY | Phase 1 benchmark: region target × phase 1 potential-index share |
| segment_id / segment_name | string | – | k-means peer group (S1–S5) |
| model_flag | string | – | `over` / `under` / `none`: target ÷ model potential outside 1 ± band (band from costs, ±25%) |
| rule_flag | string | – | `over` / `under` / `none`: phase 1 rule (ratio > 1.25 / < 0.80) |
| flags_agree | bool | – | model_flag == rule_flag |

`split.json` records the train/test split (test dealers, months, seed).

## Built-in relationships

These are the "true" rules in `generate_data.py`. The models are checked against them in `docs/model_note.md` (PASS/FAIL table).

**Real sales** (constant Nov-2024 prices, per dealer × category × month) = calibration × all of the following:

| # | Relationship | Formula in the generator |
|---|---|---|
| R1 | Sales scale with catchment households, slightly concave | × households_c^0.90 |
| R2 | Higher income raises sales, more strongly for Dishwasher, AC and TV | × (income_index ÷ 100)^e, e = 1.4 Dishwasher, 1.3 AC, 1.1 TV, 0.6–0.7 others |
| R3 | New homes need white goods, 1–3 month lag | × (1 + g × new homes per 1,000 hh, mean of months m−1…m−3), g = 0.12 Refrigerator / Washing / Oven, 0.15 Dishwasher, 0 others |
| R4 | More rivals per 10k households lower sales, diminishing (log) | × (1 + rivals per 10k hh)^−0.35 |
| R5 | Larger households buy more washers and fridges | × (household size ÷ 3)^s, s = 1.2 Washing machine, 0.8 Refrigerator, 0 others |
| R6 | Hot months raise AC sales sharply above ~24°C | AC seasonal factor = 0.2 + 0.35 × max(0, temp − 24)^1.4 |
| R7 | Seasonality and inflation | Calendar seasonality (TV ×1.6 Nov, ×1.4 Dec; small appliances peak Nov); nominal = real × CPI |
| R8 | Districts come from 5 hidden archetypes | Affluent urban core, Fast-growing suburb, Saturated competitive centre, Large-family heartland, Small-town low density. Each archetype sets the mean income, household size, housing growth, rival density and urban flag. **The label is not saved in data/.** |
| R9 | Unobserved dealer quality | × quality, log-normal sd 0.18 (≈ ±18%), mean 1. Catchment cannot explain it. |
| R10 | Targets are imperfect and do **not** drive sales | target = planner potential × factor: 18 dealers × U(1.38, 1.75) (too high), 18 × U(0.50, 0.70) (too low), the rest × U(0.88, 1.12). Sales never use the target. |

Noise: dealer-month shock sd 0.05 and row noise sd 0.08 (log). The Arçelik brand share rises with income.

**EMPEROR Sarp Sergin Ünal** (D029) is built on purpose to be the best dealer:
- strongest catchment: Kadıköy, income index ≥ 188, 1,500 m² (87% of the district catchment), Affluent urban core
- fair target (factor 0.97)
- high dealer quality (×1.58)

It is #1 by sales and sells about 1.9× its model potential.

## Hidden truth (not data)

`truth/hidden_truth.csv` (per dealer: archetype, quality, target factors, designed over/under) and `truth/parameters.json` are written for **evaluation only**. No split, feature or model code reads them. They are opened after the models are finished: to score the relationship checks (R9, R10), to compute the adjusted Rand index of the segments, and to measure how well the flags recover the designed mis-targeting.
