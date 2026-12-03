"""
run_all.py - run the full phase 2 pipeline from a CLEAN state, in order:
generate_data -> split -> train_model -> segment -> build_dashboard.
Deletes previous outputs first (models/, split.json, predictions.csv, dashboard/index.html).

Run:  python scripts/run_all.py            (add --test to also run the browser test)
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in [os.path.join(ROOT, "models"), os.path.join(ROOT, "truth")]:
    shutil.rmtree(p, ignore_errors=True)
for f in ["data/split.json", "data/predictions.csv", "dashboard/index.html"]:
    if os.path.exists(os.path.join(ROOT, f)):
        os.remove(os.path.join(ROOT, f))
print("clean state: removed models/, truth/, split.json, predictions.csv, dashboard/index.html\n")

steps = ["generate_data.py", "split.py", "train_model.py", "segment.py", "build_dashboard.py"]
if "--test" in sys.argv:
    steps.append("test_dashboard.py")
for s in steps:
    print(f"===== {s} " + "=" * (60 - len(s)))
    r = subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"{s} failed (exit {r.returncode})")
print("\nPipeline finished: all steps succeeded.")
