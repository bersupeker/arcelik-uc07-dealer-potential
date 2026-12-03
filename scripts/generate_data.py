"""
generate_data.py (phase 2) - reproducible dummy data for Arçelik Use case 07
(Dealer potential, fair targets & incentive design).

Writes to data/:
  districts.csv, dealers.csv, monthly_sales.csv          (same columns as phase 1)
  province_monthly_weather.csv  (province, month, avg_temp_c)
  price_index.csv               (month, cpi_index; Nov 2024 = 100)
  district_monthly_housing.csv  (district_id, month, new_housing_units; from Nov 2023 so lags exist)
and the generator's hidden truth to truth/hidden_truth.csv (archetype + dealer quality +
target factors). The truth file is NOT data: no model reads it; it is used only after the
models are finished, to check that they found the built-in relationships.

Built-in relationships (also listed in data/data_dictionary.md):
  R1 real sales ∝ catchment_households^0.9               (proportional, slightly concave)
  R2 × (income_index/100)^e_c, e = 1.4 Dishwasher, 1.3 AC, 1.1 TV, 0.6-0.7 others
  R3 × (1 + g_c × new homes per 1,000 hh, avg of the 3 previous months), g > 0 only for
       Refrigerator / Washing machine / Dishwasher / Oven  (1–3 month lag)
  R4 × (1 + rival stores per 10k hh)^-0.35                (log, diminishing)
  R5 × (avg_household_size/3)^s_c, s = 1.2 Washing machine, 0.8 Refrigerator, 0 others
  R6 AC demand = 0.2 + 0.35 × max(0, temp − 24°C)^1.4    (sharp rise above ~24°C)
  R7 seasonality (TV peaks Nov/Dec) + CPI inflation ~2.6%/m then ~2.0%/m (nominal = real × CPI)
  R8 districts come from 5 hidden archetypes (not saved in data/)
  R9 unobserved dealer quality, log-normal sd 0.18 (≈ ±18%)
  R10 targets = planner's potential × misalignment factor (15% too high, 15% too low);
       targets never enter the sales equation.

Run:  python scripts/generate_data.py
"""
import json
import os

import numpy as np
import pandas as pd

SEED = 20241101
rng = np.random.default_rng(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data")
TRUTH = os.path.join(ROOT, "truth")
os.makedirs(OUT, exist_ok=True)
os.makedirs(TRUTH, exist_ok=True)

EMPEROR_NAME = "EMPEROR Sarp Sergin Ünal"

# ------------------------------------------------------------------ geography
# province: (code, NUTS-1 region, income offset, household-size offset)
PROVINCES = {
    "İstanbul":  ("IST", "TR1 İstanbul", 8, 0.00),
    "Ankara":    ("ANK", "TR5 Batı Anadolu", 4, 0.00),
    "Konya":     ("KON", "TR5 Batı Anadolu", -3, 0.10),
    "İzmir":     ("IZM", "TR3 Ege", 3, -0.10),
    "Bursa":     ("BUR", "TR4 Doğu Marmara", 0, 0.00),
    "Antalya":   ("ANT", "TR6 Akdeniz", 0, -0.05),
    "Adana":     ("ADA", "TR6 Akdeniz", -4, 0.10),
    "Gaziantep": ("GAZ", "TRC Güneydoğu Anadolu", -8, 0.30),
}

# hidden archetypes: income (mean, sd), household size, housing growth, rivals per 10k hh, urban
ARCH = {
    "A": dict(name="Affluent urban core", inc=(170, 13), hh=(2.60, 0.18), growth=(0.60, 0.15), rival=(2.3, 0.45), urban=1),
    "S": dict(name="Fast-growing suburb", inc=(122, 10), hh=(3.15, 0.18), growth=(2.40, 0.35), rival=(0.9, 0.30), urban=1),
    "C": dict(name="Saturated competitive centre", inc=(106, 9), hh=(2.90, 0.18), growth=(0.80, 0.15), rival=(3.4, 0.50), urban=1),
    "H": dict(name="Large-family heartland", inc=(84, 7), hh=(3.75, 0.20), growth=(1.00, 0.18), rival=(1.4, 0.35), urban=1),
    "T": dict(name="Small-town low density", inc=(72, 7), hh=(3.30, 0.18), growth=(0.70, 0.15), rival=(1.0, 0.30), urban=0),
}

# (province, district, approx population in thousands, hidden archetype)
DISTRICTS = [
    ("İstanbul", "Esenyurt", 978, "S"), ("İstanbul", "Küçükçekmece", 790, "C"), ("İstanbul", "Pendik", 745, "S"),
    ("İstanbul", "Ümraniye", 725, "C"), ("İstanbul", "Bağcılar", 720, "H"), ("İstanbul", "Bahçelievler", 575, "C"),
    ("İstanbul", "Sultangazi", 540, "H"), ("İstanbul", "Üsküdar", 520, "A"), ("İstanbul", "Maltepe", 520, "A"),
    ("İstanbul", "Başakşehir", 505, "S"), ("İstanbul", "Gaziosmanpaşa", 490, "H"), ("İstanbul", "Kadıköy", 480, "A"),
    ("İstanbul", "Kartal", 475, "C"), ("İstanbul", "Kağıthane", 455, "C"), ("İstanbul", "Esenler", 440, "H"),
    ("İstanbul", "Ataşehir", 415, "A"), ("İstanbul", "Beylikdüzü", 400, "S"), ("İstanbul", "Sarıyer", 345, "A"),
    ("İstanbul", "Şişli", 265, "C"), ("İstanbul", "Beşiktaş", 175, "A"),
    ("Ankara", "Keçiören", 940, "C"), ("Ankara", "Çankaya", 920, "A"), ("Ankara", "Yenimahalle", 700, "C"),
    ("Ankara", "Mamak", 690, "H"), ("Ankara", "Etimesgut", 620, "S"), ("Ankara", "Sincan", 570, "H"),
    ("Ankara", "Altındağ", 400, "H"), ("Ankara", "Pursaklar", 160, "S"), ("Ankara", "Gölbaşı", 150, "S"),
    ("İzmir", "Buca", 510, "C"), ("İzmir", "Karabağlar", 480, "C"), ("İzmir", "Bornova", 450, "A"),
    ("İzmir", "Karşıyaka", 345, "A"), ("İzmir", "Konak", 330, "C"), ("İzmir", "Bayraklı", 300, "S"),
    ("İzmir", "Çiğli", 210, "S"), ("İzmir", "Menemen", 190, "T"),
    ("Bursa", "Osmangazi", 890, "C"), ("Bursa", "Yıldırım", 650, "H"), ("Bursa", "Nilüfer", 500, "A"),
    ("Bursa", "İnegöl", 295, "T"), ("Bursa", "Gemlik", 120, "T"),
    ("Antalya", "Kepez", 600, "S"), ("Antalya", "Muratpaşa", 510, "A"), ("Antalya", "Alanya", 350, "C"),
    ("Antalya", "Manavgat", 250, "T"), ("Antalya", "Konyaaltı", 200, "S"), ("Antalya", "Serik", 135, "T"),
    ("Konya", "Selçuklu", 690, "S"), ("Konya", "Karatay", 370, "H"), ("Konya", "Meram", 350, "C"),
    ("Konya", "Ereğli", 150, "T"), ("Konya", "Akşehir", 95, "T"),
    ("Adana", "Seyhan", 790, "C"), ("Adana", "Yüreğir", 410, "H"), ("Adana", "Çukurova", 400, "A"),
    ("Adana", "Sarıçam", 200, "S"), ("Adana", "Ceyhan", 160, "T"),
    ("Gaziantep", "Şahinbey", 950, "H"), ("Gaziantep", "Şehitkamil", 800, "S"), ("Gaziantep", "Nizip", 150, "T"),
    ("Gaziantep", "İslahiye", 70, "T"),
]
N_DEALERS = 120

# ------------------------------------------------------------------ calendar
MONTHS = pd.period_range("2024-11", "2026-10", freq="M")
H_MONTHS = pd.period_range("2023-11", "2026-10", freq="M")  # housing history for lags / trailing 12m
NM, NH0 = len(MONTHS), 12                                   # sales month m = housing index m + 12
BRANDS = ["Arçelik", "Beko"]
CATS = ["Refrigerator", "Washing machine", "Dishwasher", "Oven/Cooker", "TV", "Air conditioner", "Small appliances"]
AC = CATS.index("Air conditioner")
NAT_BRAND = np.array([0.58, 0.42])
NAT_CAT = np.array([0.22, 0.18, 0.10, 0.09, 0.18, 0.12, 0.11])
PRICE_NOV24 = np.array([34000, 23000, 21000, 16000, 26000, 30000, 3200])
BRAND_PRICE = np.array([1.12, 0.88])

# built-in relationship parameters (see docstring)
HH_ELAST = 0.90
E_INC = np.array([0.6, 0.6, 1.4, 0.6, 1.1, 1.3, 0.7])
G_NH = np.array([0.12, 0.12, 0.15, 0.12, 0.0, 0.0, 0.0])
RIVAL_EXP = -0.35
S_HH = np.array([0.8, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
QUALITY_SD = 0.18

# calendar seasonality for non-AC categories (Jan..Dec); AC is driven by temperature instead
SEASON = np.array([
    [0.85, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25, 1.25, 1.05, 0.95, 1.00, 0.85],  # Refrigerator
    [0.95, 0.95, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.05, 1.00, 1.10, 1.00],  # Washing
    [0.95, 0.95, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.15, 1.00],  # Dishwasher
    [0.90, 0.90, 1.00, 1.05, 1.00, 0.95, 0.95, 0.95, 1.05, 1.10, 1.15, 1.00],  # Oven
    [0.85, 0.80, 0.85, 0.85, 0.85, 0.90, 0.95, 0.85, 0.90, 1.00, 1.60, 1.40],  # TV
    [1.00] * 12,                                                                # AC (temperature)
    [0.90, 0.85, 0.95, 0.95, 1.00, 0.95, 0.95, 0.95, 1.00, 1.00, 1.40, 1.30],  # Small
])
SEASON = SEASON / SEASON.mean(axis=1, keepdims=True)

# monthly climate normals (°C, Jan..Dec) - rounded long-term averages
NORMALS = {
    "İstanbul":  [6.0, 6.2, 8.0, 12.0, 17.0, 22.0, 24.5, 24.6, 21.0, 16.5, 12.0, 8.0],
    "Ankara":    [0.5, 2.0, 6.0, 11.0, 16.0, 20.5, 24.0, 24.0, 19.5, 13.5, 7.0, 2.5],
    "İzmir":     [9.0, 10.0, 12.5, 16.5, 21.5, 26.5, 28.5, 28.5, 24.5, 19.5, 14.0, 10.5],
    "Bursa":     [5.5, 6.5, 9.0, 13.0, 18.0, 22.5, 25.0, 25.0, 20.5, 15.5, 10.5, 7.0],
    "Antalya":   [10.5, 11.0, 13.0, 16.5, 21.0, 26.0, 29.0, 29.0, 25.5, 20.5, 15.5, 12.0],
    "Konya":     [0.0, 1.5, 5.5, 11.0, 16.0, 20.5, 24.0, 23.5, 19.0, 12.5, 6.0, 1.5],
    "Adana":     [10.0, 11.0, 14.0, 18.0, 22.5, 26.5, 28.5, 29.0, 26.5, 21.5, 15.5, 11.5],
    "Gaziantep": [3.0, 4.5, 8.5, 13.5, 19.0, 24.5, 28.5, 28.0, 23.5, 17.0, 9.5, 4.5],
}


def ac_demand(temp):
    return 0.2 + 0.35 * np.maximum(0.0, temp - 24.0) ** 1.4


# ------------------------------------------------------------------ districts
rows, arche, counter = [], [], {}
for prov, dist, popk, a in DISTRICTS:
    code, region, inc_off, hh_off = PROVINCES[prov]
    p = ARCH[a]
    counter[code] = counter.get(code, 0) + 1
    pop = int(round(popk * 1000 * rng.uniform(0.97, 1.03), -1))
    inc = int(round(rng.normal(*p["inc"]) + inc_off))
    if dist == "Kadıköy":
        inc = max(inc, 188)                      # strongest catchment for the easter-egg dealer
    hhs = float(np.clip(rng.normal(*p["hh"]) + hh_off, 2.4, 4.3))
    households = int(round(pop / hhs))
    rival_density = max(0.4, rng.normal(*p["rival"]))
    rivals = int(max(2, round(rival_density * households / 10000)))
    growth = max(0.2, rng.normal(*p["growth"]))
    rows.append(dict(district_id=f"{code}{counter[code]:02d}", province=prov, district=dist, region=region,
                     population=pop, households=households, avg_household_size=round(pop / households, 2),
                     income_index=inc, new_housing_units_12m=0, rival_stores=rivals, urban_flag=p["urban"]))
    arche.append((f"{code}{counter[code]:02d}", a, growth))
districts = pd.DataFrame(rows)
growth = np.array([g for _, _, g in arche])

# monthly new housing (completions / occupancy permits), Nov 2023 – Oct 2026
H_SEAS = np.array([0.80, 0.85, 0.95, 0.95, 1.00, 1.00, 0.95, 0.95, 1.00, 1.00, 1.05, 1.60])  # Dec peak
H_SEAS = H_SEAS / H_SEAS.mean()
hcal = np.array([p.month for p in H_MONTHS]) - 1
t = np.arange(len(H_MONTHS))
housing = np.zeros((len(districts), len(H_MONTHS)))
for i, d in districts.iterrows():
    base = d.households * 0.011 * growth[i] / 12
    wave = 1 + 0.25 * np.sin(2 * np.pi * t / 18 + rng.uniform(0, 2 * np.pi))
    housing[i] = np.round(base * H_SEAS[hcal] * wave * np.exp(rng.normal(0, 0.12, len(t))))
districts["new_housing_units_12m"] = housing[:, -12:].sum(axis=1).astype(int)

# ------------------------------------------------------------------ dealers
n_d = len(districts)
alloc = np.ones(n_d, dtype=int)
kad = int(districts.index[districts.district == "Kadıköy"][0])
alloc[kad] = 2
remaining = N_DEALERS - alloc.sum()
pop = districts.population.values.astype(float)
while remaining > 0:
    score = pop / (alloc + 0.5)
    score[alloc >= 4] = -1
    score[kad] = -1
    i = int(np.argmax(score))
    alloc[i] += 1
    remaining -= 1

NAME_A = ["Yıldız", "Doğan", "Akın", "Kaya", "Demir", "Çelik", "Şahin", "Aydın", "Öztürk", "Arslan",
          "Koç Kardeşler", "Kurt", "Özdemir", "Polat", "Erdem", "Güneş", "Bulut", "Deniz", "Ekin", "Ufuk",
          "Toprak", "Çınar", "Ege", "Marmara", "Anadolu", "Başkent", "Akdeniz", "Ünlü", "Gök", "Tuna",
          "Işık", "Pınar", "Saray", "Kervan", "Lale", "Sedef", "Altın", "Gümüş", "Akyol", "Karaca",
          "Tekin", "Uslu", "Yalçın", "Ateş", "Sönmez", "Bayram", "Kılıç", "Er", "Duman", "Ilgaz"]
NAME_B = ["Elektrik", "Ticaret", "Beyaz Eşya", "Dayanıklı Tüketim", "Elektronik", "Ev Aletleri",
          "Elektrik & Oğulları", "Home Store", "Mağazacılık"]
REPS = {"İstanbul": ["Ayşe Kara", "Mehmet Öz", "Zeynep Arı", "Burak Tan"], "Ankara": ["Elif Sezer", "Can Yücel"],
        "İzmir": ["Deniz Akar", "Selin Ova"], "Bursa": ["Murat Ulu"], "Antalya": ["Ece Durmaz"],
        "Konya": ["Hakan Bilge"], "Adana": ["Gizem Kurtuluş"], "Gaziantep": ["Okan Şimşek"]}
used_names = set()


def fictional_name():
    while True:
        nm = f"{rng.choice(NAME_A)} {rng.choice(NAME_B)}"
        if nm not in used_names:
            used_names.add(nm)
            return nm


def sqm_for_tier(tier):
    lo, hi = {"A": (600, 1500), "B": (300, 590), "C": (120, 290)}[tier]
    return int(round(rng.uniform(lo, hi), -1))


dealers, did = [], 0
for i, d in districts.iterrows():
    reps = REPS[d.province]
    for k in range(alloc[i]):
        did += 1
        if d.district == "Kadıköy" and k == 0:
            name, dtype, tier, sqm, year = EMPEROR_NAME, "Exclusive", "A", 1500, 1998
        elif d.district == "Kadıköy":
            name, dtype, tier, sqm, year = fictional_name(), "Multi-brand", "C", 220, int(rng.integers(2005, 2022))
        else:
            name = fictional_name()
            dtype = "Exclusive" if rng.random() < 0.65 else "Multi-brand"
            pr = np.array([0.38, 0.40, 0.22]) if d.income_index > 130 else np.array([0.27, 0.40, 0.33])
            tier = str(rng.choice(["A", "B", "C"], p=pr))
            sqm, year = sqm_for_tier(tier), int(rng.integers(1985, 2024))
        dealers.append(dict(dealer_id=f"D{did:03d}", dealer_name=name, district_id=d.district_id, province=d.province,
                            dealer_type=dtype, tier=tier, store_sqm=sqm, opening_year=year,
                            sales_rep=reps[(i + k) % len(reps)]))
dealers = pd.DataFrame(dealers)
n = len(dealers)
emp = int(np.where(dealers.dealer_name == EMPEROR_NAME)[0][0])

# ------------------------------------------------------------------ weather & prices
cal = np.array([p.month for p in MONTHS]) - 1
anomaly = np.where(np.isin(np.arange(NM), [7, 8, 9]), 1.2, 0.0)   # hot summer 2025
wrows = []
temp = {}
for prov in PROVINCES:
    tt = np.array(NORMALS[prov])[cal] + anomaly + rng.normal(0, 0.6, NM)
    temp[prov] = np.round(tt, 1)
    for m in range(NM):
        wrows.append((prov, str(MONTHS[m]), temp[prov][m]))
weather = pd.DataFrame(wrows, columns=["province", "month", "avg_temp_c"])

infl = np.where(np.arange(NM) < 12, 0.026, 0.020) + rng.normal(0, 0.002, NM)
cpi = 100 * np.cumprod(np.r_[1.0, 1 + infl[1:]])
price_index = pd.DataFrame({"month": [str(p) for p in MONTHS], "cpi_index": np.round(cpi, 3)})
cpi = price_index.cpi_index.values                      # use the rounded, published values
INFL_PLAN = np.where(np.arange(NM) < 12, 0.022, 0.019)  # planners assumed lower inflation
level_plan = np.empty(NM)
for y in (0, 1):
    for k in range(12):
        level_plan[12 * y + k] = (1.022 ** 12 if y else 1.0) * (1 + INFL_PLAN[12 * y]) ** k

# ------------------------------------------------------------------ catchment & expected real sales
dd = dealers.merge(districts.drop(columns=["province"]), on="district_id")
dd["share"] = dd.store_sqm / dd.groupby("district_id").store_sqm.transform("sum")
hh_c = (dd.households * dd.share).values
rd = (dd.rival_stores / dd.households * 10000).values
inc = dd.income_index.values.astype(float)
hhs = dd.avg_household_size.values
dist_idx = dd.district_id.map({x: i for i, x in enumerate(districts.district_id)}).values
house_c = housing[dist_idx] * dd.share.values[:, None]                     # catchment units, 36 months
nh_lag = np.stack([house_c[:, NH0 + m - 3:NH0 + m].mean(axis=1) for m in range(NM)], axis=1) / hh_c[:, None] * 1000
temps = np.stack([temp[p] for p in dd.province], axis=0)                    # dealer × month
temps_norm = np.stack([np.array(NORMALS[p])[cal] for p in dd.province], axis=0)


def structural(temps_used):
    """Expected real (Nov-2024 TRY) sales per dealer × category × month, before calibration."""
    s = np.zeros((n, 7, NM))
    for c in range(7):
        base = (hh_c ** HH_ELAST) * (inc / 100) ** E_INC[c] * (1 + rd) ** RIVAL_EXP * (hhs / 3) ** S_HH[c]
        seas = ac_demand(temps_used) if c == AC else SEASON[c, cal][None, :]
        s[:, c, :] = base[:, None] * (1 + G_NH[c] * nh_lag) * seas
    return s


S_act, S_plan = structural(temps), structural(temps_norm)
W_C = NAT_CAT * 210 * hh_c.sum() * NM / S_act.sum(axis=(0, 2))        # ≈ ₺210 / household / month
E_act = S_act * W_C[None, :, None]                                     # expected given real weather
E_plan = S_plan * W_C[None, :, None]                                   # planner view (climate normals)

# ------------------------------------------------------------------ dealer quality & targets
quality = np.exp(rng.normal(0, QUALITY_SD, n) - QUALITY_SD ** 2 / 2)   # mean 1, unobserved
f = rng.uniform(0.88, 1.12, n)
others = np.array([i for i in range(n) if i != emp])
perm = rng.permutation(others)
n_mis = int(round(0.15 * n))
over_ids, under_ids = perm[:n_mis], perm[n_mis:2 * n_mis]
f[over_ids] = rng.uniform(1.38, 1.75, n_mis)
f[under_ids] = rng.uniform(0.50, 0.70, n_mis)
f[emp] = 0.97
f_year = np.stack([f, f * rng.uniform(0.95, 1.05, n)], axis=1)
f_year[emp] = [0.97, 0.96]
STRETCH = 1.03

ar_share = np.clip(0.56 + 0.10 * (inc - 100) / 100 + rng.normal(0, 0.04, n), 0.40, 0.75)
brand_mix = np.stack([ar_share, 1 - ar_share], axis=1)


def simulate(q_emp):
    q = quality.copy()
    q[emp] = q_emp
    r = np.random.default_rng(SEED + 1)
    shock = np.exp(r.normal(0, 0.05, (n, NM)))
    real = np.zeros((n, 2, 7, NM))
    for c in range(7):
        for b in range(2):
            noise = np.exp(r.normal(0, 0.08, (n, NM)))
            real[:, b, c, :] = E_act[:, c, :] * q[:, None] * brand_mix[:, b:b + 1] * shock * noise
    return real, q


q_emp = 1.40
for _ in range(60):
    real, q_used = simulate(q_emp)
    tot = (real * cpi[None, None, None, :]).sum(axis=(1, 2, 3))
    if tot[emp] > 1.06 * np.sort(np.delete(tot, emp))[-1]:
        break
    q_emp *= 1.03
print(f"EMPEROR quality factor = {q_emp:.3f}")

fy = f_year[:, (np.arange(NM) >= 12).astype(int)]
target = np.zeros((n, 2, 7, NM))
for c in range(7):
    for b in range(2):
        target[:, b, c, :] = E_plan[:, c, :] * fy * STRETCH * NAT_BRAND[b] * level_plan[None, :] * 100 / 100

# ------------------------------------------------------------------ monthly_sales.csv
recs = []
mlabels = [str(p) for p in MONTHS]
for i in range(n):
    for b in range(2):
        for c in range(7):
            nominal = real[i, b, c] * cpi / 100
            price = PRICE_NOV24[c] * BRAND_PRICE[b] * cpi / 100
            a = np.round(nominal).astype(np.int64)
            tg = np.round(target[i, b, c]).astype(np.int64)
            u = np.maximum(0, np.round(nominal / price)).astype(int)
            for m in range(NM):
                recs.append((mlabels[m], dealers.dealer_id[i], BRANDS[b], CATS[c], tg[m], a[m], u[m]))
sales = pd.DataFrame(recs, columns=["month", "dealer_id", "brand", "category", "target_try", "actual_try", "units"])

hrows = [(districts.district_id[i], str(H_MONTHS[k]), int(housing[i, k]))
         for i in range(len(districts)) for k in range(len(H_MONTHS))]
housing_df = pd.DataFrame(hrows, columns=["district_id", "month", "new_housing_units"])

enc = dict(index=False, encoding="utf-8-sig")
districts.to_csv(os.path.join(OUT, "districts.csv"), **enc)
dealers.to_csv(os.path.join(OUT, "dealers.csv"), **enc)
sales.to_csv(os.path.join(OUT, "monthly_sales.csv"), **enc)
weather.to_csv(os.path.join(OUT, "province_monthly_weather.csv"), **enc)
price_index.to_csv(os.path.join(OUT, "price_index.csv"), **enc)
housing_df.to_csv(os.path.join(OUT, "district_monthly_housing.csv"), **enc)

# hidden truth - evaluation only, never a model input
amap = {d: a for d, a, _ in arche}
truth = pd.DataFrame({"dealer_id": dealers.dealer_id, "district_id": dealers.district_id,
                      "archetype": dealers.district_id.map(amap),
                      "archetype_name": dealers.district_id.map(amap).map({k: v["name"] for k, v in ARCH.items()}),
                      "quality": np.round(q_used, 4), "target_factor_y1": np.round(f_year[:, 0], 4),
                      "target_factor_y2": np.round(f_year[:, 1], 4),
                      "designed": np.where(np.isin(np.arange(n), over_ids), "over",
                                           np.where(np.isin(np.arange(n), under_ids), "under", "fair"))})
truth.to_csv(os.path.join(TRUTH, "hidden_truth.csv"), **enc)
with open(os.path.join(TRUTH, "README.md"), "w", encoding="utf-8") as fh:
    fh.write("# Hidden generator truth\n\nWritten by `generate_data.py` for **evaluation only** "
             "(relationship PASS/FAIL table, adjusted Rand index of the segments). No model, split or "
             "feature code reads this folder; it is opened only after the models are fitted.\n")
with open(os.path.join(TRUTH, "parameters.json"), "w", encoding="utf-8") as fh:
    json.dump({"HH_ELAST": HH_ELAST, "E_INC": dict(zip(CATS, E_INC.tolist())), "G_NH": dict(zip(CATS, G_NH.tolist())),
               "RIVAL_EXP": RIVAL_EXP, "S_HH": dict(zip(CATS, S_HH.tolist())), "QUALITY_SD": QUALITY_SD,
               "AC": "0.2 + 0.35*max(0, T-24)^1.4", "EMPEROR_quality": round(q_emp, 3)}, fh, indent=2, ensure_ascii=False)

for nm, df in [("districts.csv", districts), ("dealers.csv", dealers), ("monthly_sales.csv", sales),
               ("province_monthly_weather.csv", weather), ("price_index.csv", price_index),
               ("district_monthly_housing.csv", housing_df)]:
    print(f"{nm:<30} {len(df):>6} rows")
print(f"designed misalignment: {n_mis} over-targeted, {n_mis} under-targeted of {n} dealers")
print("archetypes:", pd.Series([a for _, a, _ in arche]).value_counts().to_dict())
