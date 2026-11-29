# Link Checker: explainable phishing URL detection for small business staff

ICT6001 Applied Project, APIC. Team: Muhammad Daaniyal Kamal Khan (202600391), Rutvi Jani (202500567).

A free tool that lets staff check a link **before** clicking it. It reads only the text of the URL, never opens it, scores it with a calibrated tree model, and explains the verdict in three plain-English reasons, using SHAP.

| Verdict | When |
| --- | --- |
| **Likely phishing** | calibrated score ≥ 0.70 |
| **Unsure** | score 0.30–0.70, or the link uses a known shortener (the real address is hidden) |
| **No warning signs found** | score < 0.30 (the tool never says "safe") |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/main.py                              # uses the trained model in models/
pytest -q                                              # unit, explanation and AppTest UI tests
```

## Reproduce the results

1. **Get the data** (not committed because of size):
   - PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024), CC BY 4.0:
     <https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset>.
     Save the CSV as `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`.
   - Tranco top-1M list (Le Pochat et al., 2019): <https://tranco-list.eu/>.
     Save as `data/raw/tranco_top1m.csv` (`rank,domain`, no header).
   - OpenPhish community feed, 3–20 Nov 2026: `python scripts/collect_openphish.py`
     (rebuilds the snapshots from OpenPhish's public GitHub history; already included in `data/raw/openphish_snapshots/`).
   - Genuine login pages: `data/external/login_pages.txt` (compiled by hand).
2. **Profile the data**: `python scripts/profile_data.py` → `results/profile.json`
3. **Train**: `PYTHONPATH=src python -m phishx.train` → `models/`, `results/training.json`
4. **Evaluate**: `PYTHONPATH=src python -m phishx.evaluate` → `results/metrics.json` and chart tables
5. **Figures**: `PYTHONPATH=src python scripts/make_figures.py` → `results/figures/`

## How it works

```
URL text ─► validate ─► features (website name only) ─► calibrated XGBoost ─► verdict band
                                                     └► SHAP TreeExplainer ─► 3 reasons + tip
           shortener? ───────────────────────────────────────────────────► "Unsure"
```

- **Leakage control.** Exact and normalised de-duplication (lower-case host, no default port, no `www.`, no trailing slash); 70/15/15 split grouped by registered domain (`tldextract` + Public Suffix List, private suffixes included), so no website appears in two splits; tuning with 5-fold `StratifiedGroupKFold`; external URLs whose registered domain appears anywhere in PhiUSIIL are removed.
- **Shortcut control.** Every legitimate URL in PhiUSIIL is a bare `https://www.` homepage. A model given the scheme, `www.` or the path learns URL *shape*, not phishing. The app model therefore uses 19 features of the website name only. A full-URL model is trained alongside it purely to measure the shortcut.
- **Explanations without users.** Fidelity (deletion test: removing the top-3 SHAP features changes the score more than removing 3 random ones), stability (trivial and one-character URL changes) and reading grade (Flesch–Kincaid, target Year 7 or below).

## Repository map

| Path | What |
| --- | --- |
| `src/phishx/validate.py` | input validation (FR1) |
| `src/phishx/features.py` | URL parsing, normalisation, feature builder |
| `src/phishx/data.py` | loading, de-duplication, grouped split, external sets |
| `src/phishx/train.py` | tuning and isotonic calibration of Decision Tree, Random Forest, XGBoost |
| `src/phishx/explain.py` | verdict bands, shortener rule, SHAP reasons and tips |
| `src/phishx/evaluate.py` | all reported metrics and explanation checks |
| `app/main.py` | Streamlit app: single check and CSV batch check |
| `tests/` | pytest unit tests, no-network test, Streamlit AppTest scenario |
| `scripts/` | data collection, profiling, figures |
| `results/` | metrics and tables used in the progress reports |

## Limits

URL-only detection cannot see where a shortened link goes, and it misses phishing hosted on a compromised legitimate website. Scores are a guide for staff, who make the final decision.

## Data and licences

PhiUSIIL is CC BY 4.0. OpenPhish community feed and Tranco are used for non-commercial research only, as their terms require. No checked URL is stored by the app.
