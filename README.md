# Species Monitoring & Conservation-Support Project (K-means Workbench)

A focused exploratory biodiversity monitoring workbench combining **FastAPI**, **Streamlit**, **pandas**, and **scikit-learn**. It uses **K-means Clustering** as its **sole unsupervised machine learning algorithm** — enhanced with auto-`k` selection, skew-aware `log1p` scaling, plain-English cluster labels, feature separation importance, and Euclidean centroid-distance review flags — plus optional **non-ML statistical temporal screening** when multi-period dates exist.

> **Important Scientific Limit**
> K-means identifies mathematical groups and distance from cluster centers. It **cannot prove** that a species population is declining, establish causation, guarantee recovery, or replace expert ecological assessment. A credible decline assessment requires repeated standardized observations over time — ideally including species, date, location, count/sighting information, and **survey effort**.

---

## 1. Key Capabilities (K-means Centered)

- **Optimized K-means Clustering (sole ML model):**
  - Supports clustering **observations**, **locations**, or **time periods** (`M` / `Q` / `Y`).
  - **Auto-`k` selection** across `k_min..k_max` (default `2..8`) using **Silhouette Score** (ties broken by **Calinski-Harabasz**).
  - Automatically switches to **`MiniBatchKMeans`** on large datasets (`≥ 25,000` rows).
  - Optional **`log1p` transform** on right-skewed non-negative numeric columns prior to `StandardScaler`.
  - **Plain-English cluster auto-labels** derived from each cluster's top distinguishing features (e.g., `C0: High elevation_m · Low turbidity_ntu`).
  - **Feature separation ranking ($\eta^2$)** powering **direct real-feature scatter plots** (with interactive X/Y axis pickers and unscaled median centroid markers — no PCA dependency).
  - **Centroid-distance borderline review:** Flags records farthest from their assigned cluster center (configurable percentile, default 95th) for manual review using pure K-means geometry.
- **Regional Monitoring Dashboard (landing page):** Geographic observation map (toggleable color: K-means cluster zone vs. priority tier), exploratory Monitoring Priority Index (`0–100`, **not** IUCN status), cluster-mix stacked bars, taxonomic coverage, top-50 priority species export, and Markdown executive report.
- **Optional Statistical Trend Screening (non-ML):** Early-to-late mean % change + Spearman rank correlation over calendar period gaps, with effort-normalized rates when an effort column is mapped. Automatically disabled on single-snapshot datasets.
- **Dynamic Column Mapping & Safety Guardrails:** No hard-coded column names; safe `.csv` uploads (`≤ 150 MB`, path-traversal protection); synthetic demo warning banner for `load.csv` (`SYNTHETIC_DEMO_ONLY`).

---

## 2. Project Structure

```text
SpeciesPredictionML/
├── backend/
│   ├── __init__.py
│   ├── api.py          # FastAPI backend (13 endpoints) & thread-safe SHA-256 cache
│   ├── config.py       # Paths, Kaggle metadata, K-means & safety guardrails
│   ├── dataset.py      # Kaggle/CSV retrieval, dynamic mapping, readiness, log1p/scaling
│   └── trainmodel.py   # K-means engine, statistical trend screening, dashboard & brief builders
├── frontend/
│   ├── .streamlit/config.toml  # Theme config (light/dark toggle)
│   └── main.py         # Focused 6-page Streamlit UI (HTTP client only)
├── data/               # Local/downloaded Kaggle CSVs and uploaded CSVs (gitignored)
├── .streamlit/config.toml
├── load.csv            # Clearly labeled synthetic demo CSV (SYNTHETIC_DEMO_ONLY)
├── requirements.txt
└── README.md
```

---

## 3. Data Sources

- **Synthetic Demo (`load.csv`, included):** `347` rows × `15` columns (`SYNTHETIC_DEMO_ONLY`) spanning `2024-01-04` to `2025-06-25` (`17` distinct months), `6` fictional species, `6` sites across `4` habitats (`river`, `wetland`, `forest`, `lake`), with `individual_count`, `survey_effort_hours`, water indicators, and `elevation_m`. Exists solely to let the app run out-of-the-box. **Never present outputs from `load.csv` as real wildlife findings.**
- **Recommended Real Kaggle Dataset (not committed):**
  - Title: **Global Biodiversity Occurrences** (`samyakrajbayar/global-biodiversity-occurrences`, CC BY 4.0)
  - URL: https://www.kaggle.com/datasets/samyakrajbayar/global-biodiversity-occurrences
  - Expected file: `data/occurrences.csv` (single-month GBIF snapshot `2025-01-01` to `2025-01-31`, presence-only, no survey-effort column — so Possible Decline Screening cleanly disables on it while K-means runs normally).
  - Retrieve via `kagglehub` (preferred) or the Kaggle CLI directly from the sidebar or Python (`kagglehub.dataset_download("samyakrajbayar/global-biodiversity-occurrences")`). Place any API token (`kaggle.json`) **outside this repository** at `%USERPROFILE%\.kaggle\kaggle.json` (or set `KAGGLE_USERNAME`/`KAGGLE_KEY`).

---

## 4. Setup & Run Commands

### Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Start FastAPI Backend (Terminal 1)

```powershell
.\.venv\Scripts\uvicorn.exe backend.api:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### Start Streamlit Frontend (Terminal 2)

```powershell
.\.venv\Scripts\streamlit.exe run frontend/main.py
```

By default Streamlit connects to `http://127.0.0.1:8000` (override with `SPECIES_API_URL` or the sidebar URL box).

---

## 5. FastAPI Endpoints (13 total)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, active ML engine (`K-means Clustering`), dataset flag, and cache stats |
| `GET` | `/datasets` | Local/uploaded/demo CSVs and Kaggle readiness (booleans only, no secrets) |
| `POST` | `/datasets/select` | Activate a CSV from `data/` or `load.csv` |
| `POST` | `/datasets/upload` | Upload and activate a local `.csv` file (saved to `data/uploads/`) |
| `POST` | `/datasets/kaggle-download` | Download a Kaggle dataset into `data/` (`kagglehub` preferred, CLI fallback) |
| `GET` | `/dataset/summary` | Schema, missing values, duplicates, date coverage, mapping, and readiness |
| `POST` | `/dataset/mapping` | Update column-role mapping and invalidate cached analyses |
| `POST` | `/analysis/cluster` | Run K-means clustering (`auto_k`, `log_skewed`, `unit`, `borderline_percentile`) |
| `GET` | `/analysis/trends` | Run optional non-ML statistical trend screening (disabled on single snapshots) |
| `POST` | `/analysis/conservation-brief` | Combine K-means & optional trend outputs into factual vs. cautious brief |
| `GET` | `/analysis/simple-summary` | Plain-English summary of K-means groups, borderline items, and habitat steps |
| `GET` | `/analysis/regional-dashboard` | Regional dashboard wired directly to K-means cluster zones & cache keys |
| `GET` | `/cache/status` | Cache hit/miss counters and cached analyses |

---

## 6. Streamlit UI Pages (6 total)

1. **Regional Dashboard** — Landing executive view (geo map colored by K-means cluster or priority tier, cluster-zone filter, forest filter, regional scorecard, top-50 priority species CSV export, Markdown report).
2. **Simple Summary** — Plain-English summary of K-means groups, species/places to check first, habitat best practices, and Markdown export.
3. **Overview & Mapping** — Analysis readiness, editable 12-role column mapping, missing-values chart, date coverage, and 25-row preview.
4. **K-means Clustering** — Auto-`k` / manual `k` controls, Elbow + Silhouette curves, interactive real-feature scatter plot with cluster median centers & Typicality toggle, feature separation ($\eta^2$) chart, unscaled cluster profiles, centroid-distance histogram, borderline records table, and CSV exports.
5. **Possible Decline Screening** — Non-ML statistical trend screening, effort normalization, seasonality, gap/bias diagnostics, and CSV export.
6. **Conservation Support Brief** — Factual vs. cautious brief with Markdown & JSON downloads.

---

## 7. Known Scientific & Runtime Notes

- `backend/api.py` keys `/analysis/regional-dashboard` cache entries on the exact active `kmeans_key` and `trends_key`, so re-running K-means with new parameters immediately refreshes the dashboard.
- Verification in this workspace installed `requirements.txt` into `.venv` (`pandas 3.1.2`, `scikit-learn 1.9.1`, `fastapi 0.170.3`, `streamlit 1.69.0`, `plotly 7.3.0`) and passed end-to-end checks against `load.csv`: all **13** registered routes (4 removed routes absent), path-traversal rejection (`400`), auto-`k` / manual-`k` / `locations` / `time_periods` K-means, `log1p` transform detection, cache hit + Regional Dashboard cache refresh after K-means re-run, cluster & forest filters, non-ML temporal trend screening, Simple Summary, Conservation Brief, and all **6** Streamlit `AppTest` pages (including clicking run buttons on K-means and Trends) with zero errors and zero deprecation warnings (`width="stretch"`).
