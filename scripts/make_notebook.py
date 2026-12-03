"""Writes notebooks/phase2_walkthrough.ipynb (executed afterwards with nbconvert)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Use case 07, phase 2: walkthrough\n"
       "This notebook runs the pipeline from a clean state and shows the key results. Steps: "
       "dummy data with built-in relationships → split first → model potential (CV inside training, "
       "one held-out test) → segments → dashboard.\n\n*All data is dummy.*"),
    code("import os, sys, json, subprocess\n"
         "import pandas as pd, numpy as np\n"
         "import matplotlib.pyplot as plt\n"
         "ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()\n"
         "RED, DARK, AMBER, GRAY = '#C2366F', '#5E1A45', '#C7861A', '#A895A2'   # Cotton Candy theme\n"
         "plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,\n"
         "                     'grid.color': '#F7E9F0', 'font.size': 10, 'figure.dpi': 110})"),
    md("## 1. Run the pipeline (clean state)\n`run_all.py` deletes old outputs, then runs generate_data → split → train_model → segment → build_dashboard."),
    code("r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_all.py')], cwd=ROOT, capture_output=True, text=True)\n"
         "lines = r.stdout.splitlines()\n"
         "print('\\n'.join(l for l in lines if any(k in l for k in ('PASS', 'FAIL', 'chosen', 'beats', '=====', 'band', 'Rand', 'finished'))))\n"
         "assert r.returncode == 0, r.stderr[-2000:]"),
    md("## 2. Split: test set set aside first\nLast 6 months of 20% of dealers (never seen in training); training = first 18 months of the other 80%."),
    code("sp = json.load(open(os.path.join(ROOT, 'data', 'split.json')))\n"
         "lock = json.load(open(os.path.join(ROOT, 'models', 'test_evaluated.lock')))\n"
         "print(len(sp['train_dealers']), 'train dealers', sp['train_months'], '|', len(sp['test_dealers']), 'test dealers', sp['test_months'])\n"
         "print('test evaluated', lock['evaluations'], 'time at', lock['evaluated_at'])"),
    md("## 3. Model vs baselines on held-out data"),
    code("m = json.load(open(os.path.join(ROOT, 'models', 'metrics.json')))\n"
         "print('chosen by CV inside training:', m['selection']['chosen'])\n"
         "pd.DataFrame(m['test']).T.round(3)"),
    code("sc = pd.DataFrame(m['test_scatter'])\n"
         "fig, ax = plt.subplots(figsize=(5, 4.5))\n"
         "ax.scatter(sc.pred / 1e6, sc.actual / 1e6, color=RED, alpha=.8)\n"
         "lim = max(sc.pred.max(), sc.actual.max()) / 1e6 * 1.05\n"
         "ax.plot([0, lim], [0, lim], '--', color=DARK, lw=1); ax.plot([0, lim], [0, lim * 1.15], ':', color=GRAY); ax.plot([0, lim], [0, lim * .85], ':', color=GRAY)\n"
         "ax.set(xlabel='Model (₺M, 6 months)', ylabel='Actual (₺M)', title='Held-out: 24 unseen dealers'); plt.show()"),
    md("## 4. Drivers and built-in relationships"),
    code("imp = pd.DataFrame(m['importance']).set_index('feature').importance.sort_values()\n"
         "fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))\n"
         "imp.plot.barh(ax=axes[0], color=RED); axes[0].set_title('Permutation importance (held-out)')\n"
         "for k, c, ls in [('avg_temp_c (Air conditioner)', RED, '-'), ('avg_temp_c (other categories)', GRAY, '--')]:\n"
         "    axes[1].plot(m['pdp'][k]['x'], m['pdp'][k]['y'], ls, color=c, label=k)\n"
         "axes[1].set(title='Partial dependence: temperature', xlabel='°C', ylabel='log sales'); axes[1].legend(); plt.tight_layout(); plt.show()"),
    code("pd.DataFrame(m['relationships'])"),
    md("## 5. Flag band from costs"),
    code("cc = pd.DataFrame(m['band']['curve'])\n"
         "fig, ax = plt.subplots(figsize=(7, 3.5))\n"
         "for col, c, w in [('total', RED, 2.5), ('review', GRAY, 1.5), ('missed_over', DARK, 1.5), ('missed_under', AMBER, 1.5)]:\n"
         "    ax.plot(cc.band * 100, cc[col] / 1000, color=c, lw=w, label=col)\n"
         "ax.axvline(m['band']['band'] * 100, color=RED, ls='--'); ax.set(xlabel='band ±%', ylabel='₺k per dealer', title=f\"Expected cost — chosen ±{m['band']['band']:.0%}\")\n"
         "ax.legend(); plt.show()\n"
         "print('sensitivity:', m['band']['sensitivity'])"),
    md("## 6. Segments: choosing k"),
    code("s = json.load(open(os.path.join(ROOT, 'models', 'segments.json')))\n"
         "cv = pd.DataFrame(s['curve'])\n"
         "fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))\n"
         "axes[0].plot(cv.k, cv.inertia, 'o-', color=RED); axes[0].set_title('Elbow (inertia)')\n"
         "axes[1].plot(cv.k, cv.silhouette, 'o-', color=RED); axes[1].set_title('Silhouette')\n"
         "for a in axes: a.axvline(s['k'], color=DARK, ls='--'); a.set_xlabel('k')\n"
         "plt.tight_layout(); plt.show(); print(s['reason'])"),
    code("pd.DataFrame([{k: x[k] for k in ('segment_id', 'segment_name', 'dealers', 'median_gap_pct', 'share_flagged_model', 'action')} for x in s['segments']])"),
    code("ev = json.load(open(os.path.join(ROOT, 'models', 'segments_eval.json')))\n"
         "print('Adjusted Rand index vs hidden archetypes (docs only):', round(ev['adjusted_rand_index'], 3))"),
    md("## 7. Predictions and the EMPEROR check"),
    code("p = pd.read_csv(os.path.join(ROOT, 'data', 'predictions.csv'), encoding='utf-8-sig')\n"
         "print(pd.crosstab(p.model_flag, p.rule_flag, margins=True))\n"
         "p[p.dealer_id == 'D029'].T"),
    md("Open `dashboard/index.html` for the interactive view (Segments and Model pages)."),
]
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "phase2_walkthrough.ipynb"))
print("wrote notebooks/phase2_walkthrough.ipynb")
