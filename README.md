# Arçelik AI use case 07: dealer potential, fair targets & incentive design

This project compares each dealer's sales target with what its catchment can support.
- **Phase 1** is descriptive: a hand-weighted potential index, rule-based flags and a BI dashboard.
- **Phase 2** adds two scikit-learn models: a supervised **model potential** (catchment → sales) that replaces the hand-set weights, and unsupervised **segments** (k-means on catchment) used as fair peer groups.

**All data is dummy.**

## Open the dashboard
Double-click **`dashboard/index.html`**. It is one self-contained file: data, JS, CSS and charts (hand-written SVG) are all inline. It works offline, with no server.

Pages: Overview · Catchment (phase 1 view) · Target fairness (model ↔ rule toggle) · **Segments** · **Model** · Dealers · Methodology.

## Rebuild from a clean state
Needs Python 3.9+ with pandas, numpy, scikit-learn (≥ 1.2) and joblib.

```bash
python scripts/generate_data.py    # data/*.csv + truth/ (seed 20241101, built-in relationships)
python scripts/split.py            # data/split.json – test set chosen FIRST, old lock removed
python scripts/train_model.py      # CV model choice -> one test evaluation (lock) -> drivers,
                                   # relationship PASS/FAIL, cost-based band, cross-fitted potential
                                   # -> models/*.json, data/predictions.csv
python scripts/segment.py          # k-means k=2..10, elbow + silhouette, k=5 segments, ARI vs truth
python scripts/build_dashboard.py  # checks + dashboard/index.html   (--theme pink | darkred for other colours)
python scripts/test_dashboard.py   # optional: headless browser test + docs/screenshots/*.png (Playwright)
python scripts/export_excel.py     # optional: data/arcelik_uc07_dataset.xlsx
```

Or run everything in order with `python scripts/run_all.py`.

`train_model.py` refuses to evaluate the test set twice. Re-run `split.py` to start a new experiment.

The notebook `notebooks/phase2_walkthrough.ipynb` runs the pipeline and shows the key charts.

## Folder structure
```
data/        districts, dealers, monthly_sales, province_monthly_weather, price_index,
             district_monthly_housing, predictions (.csv), split.json, data_dictionary.md
truth/       hidden generator truth (archetypes, dealer quality) – evaluation only, never a model input
models/      selection.json, metrics.json, segments.json, segments_eval.json, model.joblib,
             crossfit_potential.csv, test_predictions.csv, test_evaluated.lock
scripts/     common.py, generate_data.py, split.py, train_model.py, segment.py, build_dashboard.py,
             dashboard_template.html (dashboard source), test_dashboard.py, export_excel.py, run_all.py
dashboard/   index.html (built output – edit the template, not this file)
notebooks/   phase2_walkthrough.ipynb
docs/        model_note.md/.pdf (phase 2 hand-in), one_page_note.md/.pdf (phase 1), demo_script.md, screenshots/
```

## Configuration
- **Phase 1 thresholds:** the `RULES` and `WEIGHTS` constants at the top of the template script.
- **Model flag band:** computed from the cost constants `COST_REVIEW`, `COST_MISSED_OVER` and `COST_MISSED_UNDER` at the top of `train_model.py`.
- **Number of segments:** `BUSINESS_K` and the tie rule `SIL_TIE` in `segment.py`.
- **Theme:** PANTONE 13-2120 TN *Cotton Candy* is the default. #FFA9D6 is used as the brand fill (logo, active tab, buttons, flag badges) with dark plum text on it, and a deeper cotton-candy rose (#C2366F) for text, lines and bars so they stay readable on white. `--theme pink` and `--theme darkred` build the earlier variants.

## Environment notes
- `segment.py` includes a guarded workaround for an old `threadpoolctl` bug, which crashes KMeans on some Anaconda installs. Results are unaffected.
- `streamlit_app.py` embeds the dashboard for Streamlit Community Cloud (`requirements.txt` lists only `streamlit`).
