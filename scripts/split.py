"""
split.py - decide the train / test split FIRST, before any modelling (rule 2).

Grain: dealer × month × category. Data is over time, so nothing is shuffled:
  test  = most recent 6 months (May–Oct 2026) of a random 20% of dealers held out entirely
  train = first 18 months (Nov 2024 – Apr 2026) of the other 80% of dealers
  unused for evaluation = recent months of training dealers, early months of test dealers

Why hold out whole dealers: catchment features are unique per dealer, so testing on later
months of the same dealers would let the model memorise each dealer's (unobserved) quality.
Potential has to work for a dealer the model has never seen.

Writes data/split.json and removes any old test lock (a new split = a new experiment).
"""
import json
import os
from datetime import datetime

import numpy as np

from common import LOCK, SEED, SPLIT, read

dealers = read("dealers.csv")
months = sorted(read("price_index.csv").month)
rng = np.random.default_rng(SEED + 7)
ids = dealers.dealer_id.tolist()
test_dealers = sorted(rng.choice(ids, size=int(round(0.2 * len(ids))), replace=False).tolist())
train_dealers = sorted(set(ids) - set(test_dealers))
split = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "grain": "dealer x month x category",
    "target": "log1p(actual_try / cpi_index * 100)",
    "test_dealers": test_dealers,
    "train_dealers": train_dealers,
    "train_month_idx": list(range(0, 18)),
    "test_month_idx": list(range(18, 24)),
    "train_months": [months[0], months[17]],
    "test_months": [months[18], months[23]],
    "seed": SEED + 7,
}
assert not set(test_dealers) & set(train_dealers)
with open(SPLIT, "w", encoding="utf-8") as fh:
    json.dump(split, fh, indent=2)
if os.path.exists(LOCK):
    os.remove(LOCK)
print(f"train: {len(train_dealers)} dealers × months {months[0]}..{months[17]}")
print(f"test : {len(test_dealers)} dealers × months {months[18]}..{months[23]} (held out entirely)")
print(f"EMPEROR dealer D029 is in the {'TEST' if 'D029' in test_dealers else 'train'} group")
