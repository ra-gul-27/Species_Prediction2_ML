"""FastAPI backend for the K-means species monitoring and conservation-support app.

Provides validated REST endpoints for dataset discovery/upload/Kaggle retrieval,
dynamic column-role mapping, K-means clustering (the sole unsupervised ML algorithm),
statistical temporal trend screening (non-ML), and conservation-support brief
generation with thread-safe result caching.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path
from typing import Any, Literal

# Allow running both from inside backend/ (uvicorn api:app) and from root (uvicorn backend.api:app)
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    DEFAULT_BORDERLINE_PERCENTILE,
    DEFAULT_K_MAX,
    DEFAULT_K_MIN,
    DEFAULT_RANDOM_SEED,
    DEMO_CSV_PATH,
    MAX_UPLOAD_MB,
    MIN_PERIODS_FOR_DECLINE_SCREENING,
)
from dataset import (
    ColumnMapping,
    build_dataset_summary,
    check_kaggle_status,
    download_kaggle_dataset,
    ensure_data_dirs,
    infer_column_mapping,
    list_local_datasets,
    load_csv_dataset,
    make_json_safe,
    resolve_safe_dataset_path,
    save_uploaded_csv,
)
from trainmodel import (
    build_conservation_brief,
    build_regional_dashboard,
    build_simple_summary,
    run_decline_screening,
    run_kmeans,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Species Monitoring API (K-means Clustering)",
    description=(
        "Exploratory biodiversity monitoring backend centered on K-means clustering "
        "(with auto-k selection, feature separation, and centroid-distance review flags) "
        "plus optional non-ML temporal trend screening. Outputs support review and do NOT "
        "prove population declines."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Thread-safe in-memory state & analysis cache
# ---------------------------------------------------------------------------


class AppState:
    """Caches the active dataframe, metadata, column mapping, and analysis outputs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.df: pd.DataFrame | None = None
        self.meta: dict[str, Any] | None = None
        self.mapping: ColumnMapping | None = None
        self.analysis_cache: dict[str, dict[str, Any]] = {}
        self.latest_by_type: dict[str, dict[str, Any]] = {}
        self.latest_key_by_type: dict[str, str] = {}
        self.generation: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def load_initial_if_available(self) -> None:
        """Auto-load the largest non-demo, non-dictionary CSV in data/, else load.csv."""
        ensure_data_dirs()
        datasets = list_local_datasets()
        if not datasets:
            return
        real = [
            d
            for d in datasets
            if not d["is_synthetic_demo"] and "dictionary" not in d["name"].lower()
        ]
        if real:
            real.sort(key=lambda d: d["size_kb"], reverse=True)
            chosen = real[0]
        else:
            non_demo = [d for d in datasets if not d["is_synthetic_demo"]]
            chosen = non_demo[0] if non_demo else datasets[0]
        try:
            self.load_by_id(chosen["id"])
        except Exception:
            if DEMO_CSV_PATH.is_file():
                self.load_by_id(DEMO_CSV_PATH.name)

    def load_by_id(self, dataset_id: str) -> dict[str, Any]:
        path = resolve_safe_dataset_path(dataset_id)
        df, meta = load_csv_dataset(path)
        mapping = infer_column_mapping(df)
        with self._lock:
            self.df = df
            self.meta = meta
            self.mapping = mapping
            self.analysis_cache.clear()
            self.latest_by_type.clear()
            self.latest_key_by_type.clear()
            self.generation += 1
            return build_dataset_summary(df, meta, mapping)

    def require_loaded(self) -> tuple[pd.DataFrame, dict[str, Any], ColumnMapping]:
        with self._lock:
            if self.df is None or self.meta is None or self.mapping is None:
                raise HTTPException(
                    status_code=400,
                    detail="No dataset is currently loaded. Select a local CSV, upload a CSV, or download from Kaggle.",
                )
            return self.df, self.meta, self.mapping

    def update_mapping(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            df, meta, _ = self.require_loaded()
            new_mapping = ColumnMapping.from_dict(payload, list(df.columns))
            if (
                self.mapping is None
                or new_mapping.fingerprint() != self.mapping.fingerprint()
            ):
                self.mapping = new_mapping
                self.analysis_cache.clear()
                self.latest_by_type.clear()
                self.latest_key_by_type.clear()
                self.generation += 1
            return build_dataset_summary(df, meta, self.mapping)

    def get_or_compute(
        self, analysis_type: str, params: dict[str, Any], compute_fn: Any
    ) -> tuple[dict[str, Any], bool]:
        with self._lock:
            _, meta, mapping = self.require_loaded()
            gen = self.generation
            key_src = json.dumps(
                {
                    "ds": meta["fingerprint"],
                    "map": mapping.fingerprint(),
                    "type": analysis_type,
                    "params": params,
                },
                sort_keys=True,
                default=str,
            )
            cache_key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:24]
            if cache_key in self.analysis_cache:
                self.cache_hits += 1
                result = self.analysis_cache[cache_key]
                self.latest_by_type[analysis_type] = result
                self.latest_key_by_type[analysis_type] = cache_key
                return result, True

        result = compute_fn()
        with self._lock:
            self.cache_misses += 1
            if self.generation == gen:
                self.analysis_cache[cache_key] = result
                self.latest_by_type[analysis_type] = result
                self.latest_key_by_type[analysis_type] = cache_key
        return result, False

    def cache_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cached_entries": len(self.analysis_cache),
                "analyses_ready_for_brief": sorted(self.latest_by_type.keys()),
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            }

    def snapshot_latest(self) -> tuple[dict[str, Any], dict[str, str]]:
        with self._lock:
            return dict(self.latest_by_type), dict(self.latest_key_by_type)


STATE = AppState()
STATE.load_initial_if_available()


# ---------------------------------------------------------------------------
# Internal helpers to ensure default K-means & trend screening are available
# ---------------------------------------------------------------------------


def _ensure_defaults_for_synthesis(
    df: pd.DataFrame, mapping: ColumnMapping
) -> tuple[dict[str, Any], dict[str, str]]:
    latest, keys = STATE.snapshot_latest()

    if "kmeans" not in latest:
        km_params = {
            "numeric_cols": None,
            "categorical_cols": None,
            "n_clusters": None,
            "auto_k": True,
            "k_min": DEFAULT_K_MIN,
            "k_max": DEFAULT_K_MAX,
            "unit": "observations",
            "period_freq": "M",
            "log_skewed": True,
            "borderline_percentile": DEFAULT_BORDERLINE_PERCENTILE,
            "max_rows": 15000,
            "random_state": DEFAULT_RANDOM_SEED,
        }
        try:
            STATE.get_or_compute(
                "kmeans",
                km_params,
                lambda: run_kmeans(
                    df,
                    mapping,
                    auto_k=True,
                    k_min=DEFAULT_K_MIN,
                    k_max=DEFAULT_K_MAX,
                    unit="observations",
                    period_freq="M",
                    log_skewed=True,
                    borderline_percentile=DEFAULT_BORDERLINE_PERCENTILE,
                    max_rows=15000,
                    random_state=DEFAULT_RANDOM_SEED,
                ),
            )
        except Exception:
            pass

    if "trends" not in latest:
        t_params = {
            "freq": "M",
            "min_periods": MIN_PERIODS_FOR_DECLINE_SCREENING,
            "species_filter": None,
            "location_filter": None,
            "decline_threshold_pct": 20.0,
        }
        try:
            STATE.get_or_compute(
                "trends",
                t_params,
                lambda: run_decline_screening(df, mapping),
            )
        except Exception:
            pass

    return STATE.snapshot_latest()


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class SelectDatasetRequest(BaseModel):
    dataset_id: str = Field(
        ..., min_length=1, description="Relative path inside data/ or 'load.csv'."
    )


class KaggleDownloadRequest(BaseModel):
    slug: str | None = Field(
        default=None,
        description="Kaggle dataset slug 'owner/dataset-name'. Defaults to recommended dataset.",
    )
    auto_load_first_csv: bool = True


class ColumnMappingRequest(BaseModel):
    species_col: str | None = None
    date_col: str | None = None
    location_col: str | None = None
    count_col: str | None = None
    effort_col: str | None = None
    lat_col: str | None = None
    lon_col: str | None = None
    category_col: str | None = None
    habitat_cols: list[str] = Field(default_factory=list)
    water_indicator_cols: list[str] = Field(default_factory=list)
    numeric_feature_cols: list[str] = Field(default_factory=list)
    categorical_feature_cols: list[str] = Field(default_factory=list)


class ClusterRequest(BaseModel):
    numeric_cols: list[str] | None = None
    categorical_cols: list[str] | None = None
    n_clusters: int | None = Field(default=None, ge=2, le=15)
    auto_k: bool = True
    k_min: int = Field(default=DEFAULT_K_MIN, ge=2, le=12)
    k_max: int = Field(default=DEFAULT_K_MAX, ge=2, le=15)
    unit: Literal["observations", "locations", "time_periods"] = "observations"
    period_freq: Literal["M", "Q", "Y"] = "M"
    log_skewed: bool = True
    borderline_percentile: float = Field(
        default=DEFAULT_BORDERLINE_PERCENTILE, ge=80.0, le=99.5
    )
    max_rows: int = Field(default=15000, ge=50, le=100000)
    random_state: int = Field(default=DEFAULT_RANDOM_SEED, ge=0, le=999999)


# ---------------------------------------------------------------------------
# Endpoints (13 focused endpoints)
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service status without exposing sensitive details or credentials."""
    dataset_loaded = STATE.meta is not None
    return {
        "status": "ok",
        "service": "species-monitoring-kmeans-api",
        "ml_algorithm": "K-means Clustering",
        "dataset_loaded": dataset_loaded,
        "active_dataset_id": STATE.meta["dataset_id"] if STATE.meta else None,
        "is_synthetic_demo": (
            STATE.meta["is_synthetic_demo"] if STATE.meta else False
        ),
        "cache": STATE.cache_info(),
    }


@app.get("/datasets")
def get_available_datasets() -> dict[str, Any]:
    """List local/uploaded CSVs, the labeled demo CSV, and Kaggle readiness (no secrets)."""
    return {
        "datasets": list_local_datasets(),
        "active_dataset_id": STATE.meta["dataset_id"] if STATE.meta else None,
        "kaggle_status": check_kaggle_status(),
    }


@app.post("/datasets/select")
def select_dataset(req: SelectDatasetRequest) -> dict[str, Any]:
    """Load a local dataset from data/ or load.csv."""
    try:
        summary = STATE.load_by_id(req.dataset_id)
        return make_json_safe(summary)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a user-provided CSV into data/uploads/ and activate it."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds the {MAX_UPLOAD_MB} MB safety limit.",
        )

    try:
        saved_path: Path = save_uploaded_csv(file.filename, content)
        rel_id = saved_path.relative_to(BASE_DIR).as_posix()
        summary = STATE.load_by_id(rel_id)
        return make_json_safe(summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/kaggle-download")
def trigger_kaggle_download(req: KaggleDownloadRequest) -> dict[str, Any]:
    """Download a Kaggle dataset via kagglehub (preferred) or Kaggle CLI into data/."""
    try:
        info = download_kaggle_dataset(slug=req.slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    summary = None
    if req.auto_load_first_csv and info["downloaded_csv_files"]:
        summary = STATE.load_by_id(info["downloaded_csv_files"][0])

    return make_json_safe({"download": info, "loaded_summary": summary})


@app.get("/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    """Return active dataset size, columns, missing values, mapping, and analysis readiness."""
    df, meta, mapping = STATE.require_loaded()
    return make_json_safe(build_dataset_summary(df, meta, mapping))


@app.post("/dataset/mapping")
def update_column_mapping(req: ColumnMappingRequest) -> dict[str, Any]:
    """Update column-role mapping and invalidate cached analyses."""
    try:
        summary = STATE.update_mapping(req.model_dump())
        return make_json_safe(summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/cluster")
def analysis_cluster(req: ClusterRequest) -> dict[str, Any]:
    """Run optimized K-means clustering (the sole unsupervised ML algorithm)."""
    df, _, mapping = STATE.require_loaded()
    if req.k_min > req.k_max:
        raise HTTPException(
            status_code=400, detail="k_min must be less than or equal to k_max."
        )

    try:
        result, cached = STATE.get_or_compute(
            "kmeans",
            req.model_dump(),
            lambda: run_kmeans(
                df,
                mapping,
                numeric_cols=req.numeric_cols,
                categorical_cols=req.categorical_cols,
                n_clusters=req.n_clusters,
                auto_k=req.auto_k,
                k_min=req.k_min,
                k_max=req.k_max,
                unit=req.unit,
                period_freq=req.period_freq,
                log_skewed=req.log_skewed,
                borderline_percentile=req.borderline_percentile,
                max_rows=req.max_rows,
                random_state=req.random_state,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/analysis/trends")
def analysis_trends(
    freq: Literal["M", "Q", "Y"] = Query(default="M"),
    min_periods: int = Query(default=MIN_PERIODS_FOR_DECLINE_SCREENING, ge=2, le=50),
    species_filter: str | None = Query(default=None),
    location_filter: str | None = Query(default=None),
    decline_threshold_pct: float = Query(default=20.0, ge=5.0, le=90.0),
) -> dict[str, Any]:
    """Return non-ML statistical observation trends and possible decline signals."""
    df, _, mapping = STATE.require_loaded()
    params = {
        "freq": freq,
        "min_periods": min_periods,
        "species_filter": species_filter,
        "location_filter": location_filter,
        "decline_threshold_pct": decline_threshold_pct,
    }
    try:
        result, cached = STATE.get_or_compute(
            "trends",
            params,
            lambda: run_decline_screening(
                df,
                mapping,
                freq=freq,
                min_periods=min_periods,
                species_filter=species_filter,
                location_filter=location_filter,
                decline_threshold_pct=decline_threshold_pct,
            ),
        )
        return make_json_safe({**result, "from_cache": cached})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analysis/conservation-brief")
def analysis_conservation_brief() -> dict[str, Any]:
    """Synthesize observed summaries and cautious follow-up prompts from cached runs."""
    df, meta, mapping = STATE.require_loaded()
    latest, _ = _ensure_defaults_for_synthesis(df, mapping)
    return make_json_safe(build_conservation_brief(df, meta, mapping, latest))


@app.get("/analysis/simple-summary")
def analysis_simple_summary() -> dict[str, Any]:
    """Return a plain-English summary grounded in K-means clusters and borderline records."""
    df, meta, mapping = STATE.require_loaded()
    latest, _ = _ensure_defaults_for_synthesis(df, mapping)
    return make_json_safe(build_simple_summary(df, meta, mapping, latest))


@app.get("/analysis/regional-dashboard")
def analysis_regional_dashboard(
    region_col: str | None = Query(default=None),
    region_filter: str | None = Query(default=None),
    kingdom_filter: str | None = Query(default=None),
    cluster_filter: str | None = Query(default=None),
    forest_only: bool = Query(default=False),
    max_map_points: int = Query(default=3500, ge=100, le=5000),
) -> dict[str, Any]:
    """Return region-based monitoring dashboard data integrated with K-means cluster zones."""
    df, meta, mapping = STATE.require_loaded()
    latest, latest_keys = _ensure_defaults_for_synthesis(df, mapping)

    # Cache key includes exact K-means and trends cache keys so re-runs always refresh cleanly
    params = {
        "region_col": region_col,
        "region_filter": region_filter,
        "kingdom_filter": kingdom_filter,
        "cluster_filter": cluster_filter,
        "forest_only": forest_only,
        "max_map_points": max_map_points,
        "kmeans_key": latest_keys.get("kmeans"),
        "trends_key": latest_keys.get("trends"),
    }
    result, cached = STATE.get_or_compute(
        "regional_dashboard",
        params,
        lambda: build_regional_dashboard(
            df,
            meta,
            mapping,
            latest,
            region_col=region_col,
            region_filter=region_filter,
            kingdom_filter=kingdom_filter,
            cluster_filter=cluster_filter,
            forest_only=forest_only,
            max_map_points=max_map_points,
        ),
    )
    return make_json_safe({**result, "from_cache": cached})


@app.get("/cache/status")
def cache_status() -> dict[str, Any]:
    """Inspect backend analysis cache statistics."""
    return STATE.cache_info()
