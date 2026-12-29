"""K-means clustering (sole unsupervised ML algorithm), statistical trend screening,
and conservation-support summary builders.

All functions operate on dynamic ColumnMapping settings and make conservative,
uncertainty-aware statements. K-means groups similar records, locations, or time
periods and measures distance to cluster centers; it cannot prove population declines
or causation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score

from config import (
    DEFAULT_BORDERLINE_PERCENTILE,
    DEFAULT_K_MAX,
    DEFAULT_K_MIN,
    DEFAULT_RANDOM_SEED,
    MAX_CLUSTER_SILHOUETTE_ROWS,
    MINIBATCH_KMEANS_THRESHOLD,
    MIN_PERIODS_FOR_DECLINE_SCREENING,
    MIN_ROWS_FOR_KMEANS,
)
from dataset import (
    ColumnMapping,
    is_year_only_column,
    make_json_safe,
    parse_dates_series,
    prepare_feature_matrix,
)

# ---------------------------------------------------------------------------
# Internal helpers for K-means
# ---------------------------------------------------------------------------


def _aggregate_for_clustering_unit(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    unit: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    freq: str = "M",
) -> tuple[pd.DataFrame, list[str], list[str], str, list[str]]:
    """Optionally aggregate raw observations to locations or time periods."""
    notes: list[str] = []
    if unit == "observations":
        return df, numeric_cols, categorical_cols, "individual observation rows", notes

    if unit == "locations":
        if not mapping.location_col or mapping.location_col not in df.columns:
            raise ValueError(
                "Clustering by 'locations' requires a mapped location column."
            )
        valid_num = [c for c in numeric_cols if c in df.columns]
        agg_dict: dict[str, str] = {c: "median" for c in valid_num}
        grouped = df.dropna(subset=[mapping.location_col]).groupby(mapping.location_col)
        agg_df = (
            grouped.agg(agg_dict)
            if agg_dict
            else pd.DataFrame(index=grouped.size().index)
        )
        agg_df["record_count"] = grouped.size()
        if mapping.species_col and mapping.species_col in df.columns:
            agg_df["unique_species_count"] = grouped[mapping.species_col].nunique()
        agg_df = agg_df.reset_index()
        new_num = [c for c in agg_df.columns if c != mapping.location_col]
        notes.append(
            f"Aggregated rows by '{mapping.location_col}' using median for numeric features, "
            "plus record_count"
            + (
                " and unique_species_count."
                if "unique_species_count" in agg_df.columns
                else "."
            )
        )
        if categorical_cols:
            notes.append(
                "Categorical columns were omitted during location aggregation to avoid ambiguous mode selection."
            )
        return agg_df, new_num, [], f"locations ('{mapping.location_col}')", notes

    if unit == "time_periods":
        if not mapping.date_col or mapping.date_col not in df.columns:
            raise ValueError(
                "Clustering by 'time_periods' requires a mapped date column."
            )
        parsed = parse_dates_series(df, mapping.date_col)
        yr_only = is_year_only_column(df, mapping.date_col)
        eff_freq = "Y" if yr_only else freq
        work = df.copy()
        work["_time_period"] = parsed.dt.to_period(eff_freq).astype(str)
        work.loc[parsed.isna(), "_time_period"] = np.nan
        work = work.dropna(subset=["_time_period"])
        if work.empty:
            raise ValueError("No valid dates remained to aggregate by time period.")
        valid_num = [c for c in numeric_cols if c in work.columns]
        agg_dict = {c: "median" for c in valid_num}
        grouped = work.groupby("_time_period")
        agg_df = (
            grouped.agg(agg_dict)
            if agg_dict
            else pd.DataFrame(index=grouped.size().index)
        )
        agg_df["record_count"] = grouped.size()
        if mapping.species_col and mapping.species_col in work.columns:
            agg_df["unique_species_count"] = grouped[mapping.species_col].nunique()
        agg_df = agg_df.reset_index().sort_values("_time_period").reset_index(drop=True)
        new_num = [c for c in agg_df.columns if c != "_time_period"]
        notes.append(
            f"Aggregated rows by time period ({eff_freq}) using median for numeric features, "
            "plus record_count"
            + (
                " and unique_species_count."
                if "unique_species_count" in agg_df.columns
                else "."
            )
        )
        if categorical_cols:
            notes.append(
                "Categorical columns were omitted during time-period aggregation."
            )
        return agg_df, new_num, [], f"time periods ({eff_freq})", notes

    raise ValueError(
        "Invalid unit. Expected 'observations', 'locations', or 'time_periods'."
    )


def _fit_kmeans_estimator(
    X: np.ndarray, k: int, random_state: int
) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Fit KMeans (or MiniBatchKMeans on very large datasets) and return labels, centers, inertia."""
    if X.shape[0] >= MINIBATCH_KMEANS_THRESHOLD:
        model: Any = MiniBatchKMeans(
            n_clusters=k,
            n_init=10,
            batch_size=2048,
            random_state=random_state,
        )
    else:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = model.fit_predict(X)
    centers = model.cluster_centers_
    inertia = float(model.inertia_)
    return model, labels, centers, inertia


def _compute_feature_separation(
    X_num: np.ndarray, num_cols: list[str], labels: np.ndarray
) -> list[dict[str, Any]]:
    """Rank numeric features by between-cluster variance share (eta-squared, 0 to 1)."""
    if len(num_cols) == 0 or X_num.size == 0:
        return []
    unique_clusters = np.unique(labels)
    total_n = X_num.shape[0]
    results: list[dict[str, Any]] = []
    for idx, col in enumerate(num_cols):
        vals = X_num[:, idx]
        grand_mean = float(np.mean(vals))
        ss_total = float(np.sum((vals - grand_mean) ** 2))
        if ss_total <= 0.0:
            eta_sq = 0.0
        else:
            ss_between = 0.0
            for cid in unique_clusters:
                mask = labels == cid
                cnt = int(np.sum(mask))
                if cnt > 0:
                    c_mean = float(np.mean(vals[mask]))
                    ss_between += cnt * ((c_mean - grand_mean) ** 2)
            eta_sq = max(0.0, min(1.0, ss_between / ss_total))
        results.append(
            {
                "feature": col,
                "eta_squared": round(eta_sq, 4),
                "separation_pct": round(eta_sq * 100.0, 1),
            }
        )
    results.sort(key=lambda r: -r["eta_squared"])
    _ = total_n
    return results


def _generate_cluster_label(
    cluster_id: int,
    center_num_z: np.ndarray,
    num_cols: list[str],
    top_cat_summary: dict[str, list[dict[str, Any]]],
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a concise, plain-English label from the strongest distinguishing features."""
    traits: list[dict[str, Any]] = []
    if len(num_cols) > 0 and center_num_z.size > 0:
        order = np.argsort(np.abs(center_num_z))[::-1]
        for idx in order:
            z = float(center_num_z[int(idx)])
            if abs(z) < 0.35:
                continue
            direction = "High" if z > 0 else "Low"
            traits.append(
                {
                    "feature": num_cols[int(idx)],
                    "direction": direction,
                    "scaled_offset": round(z, 2),
                }
            )
            if len(traits) >= 2:
                break

    if traits:
        desc = " · ".join(f"{t['direction']} {t['feature']}" for t in traits)
        return f"C{cluster_id}: {desc}", traits

    # Fallback: use dominant category if numeric features are near average
    for cat_col, vals in top_cat_summary.items():
        if vals:
            return f"C{cluster_id}: {vals[0]['value']} ({cat_col})", []

    return f"C{cluster_id}: Balanced profile", []


def _fmt_num(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    if abs(val) >= 100:
        return f"{val:,.1f}"
    if abs(val) >= 1:
        return f"{val:.2f}"
    return f"{val:.3f}"


# ---------------------------------------------------------------------------
# 1. K-means clustering (sole unsupervised ML algorithm)
# ---------------------------------------------------------------------------


def run_kmeans(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    n_clusters: int | None = None,
    auto_k: bool = True,
    k_min: int = DEFAULT_K_MIN,
    k_max: int = DEFAULT_K_MAX,
    unit: str = "observations",
    period_freq: str = "M",
    log_skewed: bool = True,
    borderline_percentile: float = DEFAULT_BORDERLINE_PERCENTILE,
    max_rows: int | None = 15000,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Run optimized, reproducible K-means clustering with:
    - Auto-k selection (Silhouette + Calinski-Harabasz sweep)
    - Optional log1p transform on right-skewed non-negative numeric features
    - Plain-English cluster auto-labeling from distinguishing features
    - Feature separation ranking (eta-squared) for direct real-feature scatter plots
    - Euclidean centroid distance scoring to highlight borderline records (zero extra ML models)
    """
    sel_num = (
        numeric_cols
        if numeric_cols is not None
        else list(mapping.numeric_feature_cols)
    )
    sel_cat = (
        categorical_cols
        if categorical_cols is not None
        else list(mapping.categorical_feature_cols)
    )

    work_df, use_num, use_cat, unit_desc, agg_notes = _aggregate_for_clustering_unit(
        df, mapping, unit, sel_num, sel_cat, freq=period_freq
    )

    if len(work_df) < MIN_ROWS_FOR_KMEANS:
        raise ValueError(
            f"K-means clustering needs at least {MIN_ROWS_FOR_KMEANS} {unit_desc}, "
            f"but only {len(work_df)} available."
        )

    prep = prepare_feature_matrix(
        work_df,
        use_num,
        use_cat,
        max_rows=max_rows,
        random_state=random_state,
        log_skewed=log_skewed,
    )
    X = prep.matrix
    n_samples = X.shape[0]
    if n_samples < MIN_ROWS_FOR_KMEANS:
        raise ValueError(
            f"Only {n_samples} usable rows remained after preprocessing; need at least {MIN_ROWS_FOR_KMEANS}."
        )

    notes = list(agg_notes)
    algorithm_used = (
        "MiniBatchKMeans" if n_samples >= MINIBATCH_KMEANS_THRESHOLD else "KMeans"
    )
    if algorithm_used == "MiniBatchKMeans":
        notes.append(
            f"Used MiniBatchKMeans (batch_size=2048) for fast clustering on {n_samples:,} rows."
        )
    if prep.log_transformed_cols:
        notes.append(
            "Applied log1p scaling before StandardScaler on right-skewed non-negative column(s): "
            + ", ".join(prep.log_transformed_cols)
            + "."
        )
    if prep.sampled:
        notes.append(
            f"Subsampled {n_samples:,} of {prep.total_rows_before_sampling:,} rows reproducibly "
            f"(seed={random_state}) for responsive clustering."
        )

    # Sweep k range for Elbow + Silhouette + Calinski-Harabasz comparison
    lo = max(2, min(int(k_min), n_samples - 1))
    hi = max(lo, min(int(k_max), n_samples - 1))
    sil_idx: np.ndarray | None = None
    if n_samples > MAX_CLUSTER_SILHOUETTE_ROWS:
        rng = np.random.default_rng(random_state)
        sil_idx = np.sort(
            rng.choice(n_samples, size=MAX_CLUSTER_SILHOUETTE_ROWS, replace=False)
        )
        notes.append(
            f"Silhouette & Calinski-Harabasz scores computed on a reproducible {MAX_CLUSTER_SILHOUETTE_ROWS:,}-row subsample."
        )

    k_comparison: list[dict[str, Any]] = []
    fitted_cache: dict[int, tuple[Any, np.ndarray, np.ndarray, float]] = {}
    best_k = lo
    best_key = (-1.0, -1.0, -lo)

    for cand_k in range(lo, hi + 1):
        km_c, labels_c, centers_c, inertia_c = _fit_kmeans_estimator(
            X, cand_k, random_state
        )
        fitted_cache[cand_k] = (km_c, labels_c, centers_c, inertia_c)
        sil_val: float | None = None
        ch_val: float | None = None
        if len(set(labels_c)) >= 2:
            X_eval = X[sil_idx] if sil_idx is not None else X
            y_eval = labels_c[sil_idx] if sil_idx is not None else labels_c
            if len(set(y_eval)) >= 2:
                try:
                    sil_val = float(silhouette_score(X_eval, y_eval))
                except Exception:
                    sil_val = None
                try:
                    ch_val = float(calinski_harabasz_score(X_eval, y_eval))
                except Exception:
                    ch_val = None
        k_comparison.append(
            {
                "k": cand_k,
                "inertia": round(inertia_c, 4),
                "silhouette_score": round(sil_val, 4) if sil_val is not None else None,
                "calinski_harabasz": round(ch_val, 2) if ch_val is not None else None,
            }
        )
        score_key = (
            sil_val if sil_val is not None else -1.0,
            ch_val if ch_val is not None else -1.0,
            -cand_k,
        )
        if score_key > best_key:
            best_key = score_key
            best_k = cand_k

    recommended_k = best_k
    use_auto = bool(auto_k or n_clusters is None)
    if use_auto:
        k = recommended_k
        notes.append(
            f"Auto-selected k={k} (highest silhouette score in k={lo}..{hi})."
        )
    else:
        k = max(2, min(int(n_clusters), n_samples - 1))  # type: ignore[arg-type]
        if k != int(n_clusters):  # type: ignore[arg-type]
            notes.append(
                f"Adjusted n_clusters from {n_clusters} to {k} to fit {n_samples} rows."
            )

    if k in fitted_cache:
        _, labels, centers, inertia_selected = fitted_cache[k]
    else:
        _, labels, centers, inertia_selected = _fit_kmeans_estimator(X, k, random_state)

    # Final validation metrics for selected k
    sil_selected: float | None = None
    ch_selected: float | None = None
    matched_row = next((r for r in k_comparison if r["k"] == k), None)
    if matched_row is not None:
        sil_selected = matched_row["silhouette_score"]
        ch_selected = matched_row["calinski_harabasz"]
    elif len(set(labels)) >= 2:
        X_eval = X[sil_idx] if sil_idx is not None else X
        y_eval = labels[sil_idx] if sil_idx is not None else labels
        if len(set(y_eval)) >= 2:
            try:
                sil_selected = round(float(silhouette_score(X_eval, y_eval)), 4)
            except Exception:
                sil_selected = None
            try:
                ch_selected = round(float(calinski_harabasz_score(X_eval, y_eval)), 2)
            except Exception:
                ch_selected = None

    # Euclidean distance from each row to its assigned centroid (pure K-means metric)
    assigned_centers = centers[labels]
    centroid_distances = np.linalg.norm(X - assigned_centers, axis=1)
    eff_pct = max(80.0, min(float(borderline_percentile), 99.5))
    borderline_threshold = float(np.percentile(centroid_distances, eff_pct))
    moderate_threshold = float(np.percentile(centroid_distances, min(75.0, eff_pct - 5.0)))
    is_borderline = centroid_distances >= borderline_threshold
    typicality_labels = np.where(
        is_borderline,
        "Borderline (far from center)",
        np.where(
            centroid_distances >= moderate_threshold,
            "Moderate fit",
            "Core typical",
        ),
    )

    # Numeric block of scaled matrix for feature separation & cluster naming
    n_num = len(prep.used_numeric_cols)
    X_num = X[:, :n_num] if n_num > 0 else np.empty((n_samples, 0))
    feature_importance = _compute_feature_separation(
        X_num, prep.used_numeric_cols, labels
    )

    # Choose top-2 real numeric features for direct interpretable plotting (no PCA!)
    available_plot_features = list(prep.used_numeric_cols)
    if len(feature_importance) >= 2:
        default_plot_x = feature_importance[0]["feature"]
        default_plot_y = feature_importance[1]["feature"]
    elif len(feature_importance) == 1:
        default_plot_x = feature_importance[0]["feature"]
        default_plot_y = feature_importance[0]["feature"]
    else:
        default_plot_x = None
        default_plot_y = None

    orig = prep.original_subset.reset_index(drop=True)
    summary_df = orig.copy()
    summary_df["_cluster"] = labels
    summary_df["_dist"] = centroid_distances
    summary_df["_borderline"] = is_borderline

    # Cluster profiles + plain-English auto labels
    cluster_profiles: list[dict[str, Any]] = []
    cluster_names: dict[int, str] = {}
    centroids_unscaled: list[dict[str, Any]] = []

    for cid in sorted(int(c) for c in np.unique(labels)):
        sub = summary_df[summary_df["_cluster"] == cid]
        top_categories: dict[str, list[dict[str, Any]]] = {}
        for col in (
            mapping.location_col,
            mapping.species_col,
            mapping.category_col,
            *prep.used_categorical_cols,
        ):
            if col and col in sub.columns and col not in top_categories:
                vc = sub[col].dropna().astype(str).value_counts().head(3)
                top_categories[col] = [
                    {"value": str(idx), "count": int(cnt)} for idx, cnt in vc.items()
                ]

        center_z = centers[cid, :n_num] if n_num > 0 else np.array([])
        c_label, traits = _generate_cluster_label(
            cid, center_z, prep.used_numeric_cols, top_categories
        )
        cluster_names[cid] = c_label

        num_medians: dict[str, float | None] = {}
        num_means: dict[str, float | None] = {}
        centroid_orig: dict[str, Any] = {
            "cluster": cid,
            "cluster_name": c_label,
        }
        for col in prep.used_numeric_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            med = round(float(vals.median()), 4) if not vals.empty else None
            avg = round(float(vals.mean()), 4) if not vals.empty else None
            num_medians[col] = med
            num_means[col] = avg
            centroid_orig[col] = med
        centroids_unscaled.append(centroid_orig)

        cluster_profiles.append(
            {
                "cluster": cid,
                "cluster_name": c_label,
                "count": int(len(sub)),
                "share_pct": round((len(sub) / n_samples) * 100, 2),
                "borderline_count": int(sub["_borderline"].sum()),
                "mean_centroid_distance": round(float(sub["_dist"].mean()), 4),
                "distinguishing_features": traits,
                "numeric_medians": num_medians,
                "numeric_means": num_means,
                "top_categories": top_categories,
            }
        )

    # Readable metadata columns
    meta_cols: list[str] = []
    if unit == "locations" and mapping.location_col in orig.columns:
        meta_cols.append(mapping.location_col)
    elif unit == "time_periods" and "_time_period" in orig.columns:
        meta_cols.append("_time_period")
    else:
        for col in (
            mapping.species_col,
            mapping.location_col,
            mapping.date_col,
            mapping.count_col,
            mapping.category_col,
        ):
            if col and col in orig.columns and col not in meta_cols:
                meta_cols.append(col)

    # Build scatter plot sample & assignments preview
    plot_limit = 3000
    if n_samples > plot_limit:
        # Always include borderline records in visual sample when possible
        b_idx = np.where(is_borderline)[0]
        c_idx = np.where(~is_borderline)[0]
        rng = np.random.default_rng(random_state)
        if len(b_idx) < plot_limit:
            rem = rng.choice(c_idx, size=plot_limit - len(b_idx), replace=False)
            plot_indices = np.sort(np.concatenate([b_idx, rem]))
        else:
            plot_indices = np.sort(rng.choice(b_idx, size=plot_limit, replace=False))
        notes.append(
            f"Scatter plot displays a reproducible sample of {plot_limit:,} points out of {n_samples:,}."
        )
    else:
        plot_indices = np.arange(n_samples)

    export_limit = 5000
    export_indices = (
        np.arange(export_limit) if n_samples > export_limit else np.arange(n_samples)
    )

    def _build_record(i: int, include_all_nums: bool = False) -> dict[str, Any]:
        cid = int(labels[i])
        rec: dict[str, Any] = {
            "row_index": prep.row_indices[i],
            "cluster": cid,
            "cluster_name": cluster_names[cid],
            "centroid_distance": round(float(centroid_distances[i]), 4),
            "typicality_label": str(typicality_labels[i]),
        }
        for col in meta_cols:
            rec[col] = orig.loc[i, col]
        cols_to_copy = (
            prep.used_numeric_cols
            if include_all_nums
            else prep.used_numeric_cols[:12]
        )
        for col in cols_to_copy:
            rec[col] = orig.loc[i, col]
        return rec

    plot_points = [_build_record(int(i), include_all_nums=True) for i in plot_indices]
    assignments_full = [
        _build_record(int(i), include_all_nums=False) for i in export_indices
    ]

    # Top borderline records (farthest from assigned cluster centroid)
    borderline_indices = np.where(is_borderline)[0]
    borderline_indices = borderline_indices[
        np.argsort(centroid_distances[borderline_indices])[::-1]
    ]
    borderline_records: list[dict[str, Any]] = []
    for i_val in borderline_indices[:250]:
        idx = int(i_val)
        cid = int(labels[idx])
        devs_desc = ""
        if n_num > 0:
            diffs = np.abs(X_num[idx] - centers[cid, :n_num])
            top_order = np.argsort(diffs)[::-1][:3]
            prof_meds = cluster_profiles[
                next(p_i for p_i, p in enumerate(cluster_profiles) if p["cluster"] == cid)
            ]["numeric_medians"]
            parts = []
            for f_i in top_order:
                fname = prep.used_numeric_cols[int(f_i)]
                raw_v = pd.to_numeric(orig.loc[idx, fname], errors="coerce")
                raw_f = None if pd.isna(raw_v) else float(raw_v)
                parts.append(
                    f"{fname}={_fmt_num(raw_f)} (cluster median {_fmt_num(prof_meds.get(fname))})"
                )
            devs_desc = "; ".join(parts)
        rec = _build_record(idx, include_all_nums=False)
        rec["review_label"] = "Borderline — review record"
        rec["deviations_from_center"] = devs_desc
        borderline_records.append(rec)

    # Compact per-location cluster & borderline summary (exact across all clustered rows!)
    borderline_by_location: list[dict[str, Any]] = []
    cluster_by_location: dict[str, dict[str, Any]] = {}
    if mapping.location_col and mapping.location_col in orig.columns:
        loc_df = pd.DataFrame(
            {
                "location": orig[mapping.location_col].astype("object"),
                "cluster": labels,
                "borderline": is_borderline.astype(int),
                "dist": centroid_distances,
            }
        ).dropna(subset=["location"])
        loc_df["location"] = loc_df["location"].astype(str)
        grp = loc_df.groupby("location").agg(
            total_rows=("borderline", "size"),
            borderline_rows=("borderline", "sum"),
            mean_centroid_distance=("dist", "mean"),
        )
        grp["borderline_pct"] = (grp["borderline_rows"] / grp["total_rows"] * 100).round(2)

        dom_tbl = (
            loc_df.groupby(["location", "cluster"]).size().reset_index(name="_n")
            .sort_values("_n", ascending=False)
            .drop_duplicates(subset=["location"])
        )
        dom_map = dict(zip(dom_tbl["location"], dom_tbl["cluster"].astype(int)))
        for loc_str, r in grp.iterrows():
            dc = int(dom_map[str(loc_str)])
            cluster_by_location[str(loc_str)] = {
                "dominant_cluster": dc,
                "dominant_cluster_name": cluster_names[dc],
                "total_clustered_rows": int(r["total_rows"]),
                "borderline_rows": int(r["borderline_rows"]),
                "borderline_pct": float(r["borderline_pct"]),
                "mean_centroid_distance": round(float(r["mean_centroid_distance"]), 4),
            }

        top_loc = grp.sort_values(["borderline_rows", "borderline_pct"], ascending=False).head(15)
        borderline_by_location = [
            {
                "location": str(loc),
                "dominant_cluster_name": cluster_names[int(dom_map[str(loc)])],
                "total_rows": int(r["total_rows"]),
                "borderline_rows": int(r["borderline_rows"]),
                "borderline_pct": float(r["borderline_pct"]),
                "mean_centroid_distance": round(float(r["mean_centroid_distance"]), 4),
            }
            for loc, r in top_loc.iterrows()
        ]

    # Distance histogram for visual inspection
    hist_counts, hist_edges = np.histogram(centroid_distances, bins=24)
    distance_histogram = [
        {
            "bin_start": round(float(hist_edges[i]), 4),
            "bin_end": round(float(hist_edges[i + 1]), 4),
            "bin_center": round(float((hist_edges[i] + hist_edges[i + 1]) / 2), 4),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    return make_json_safe(
        {
            "supported": True,
            "algorithm": algorithm_used,
            "unit": unit,
            "unit_description": unit_desc,
            "n_clusters": k,
            "recommended_k": recommended_k,
            "auto_k_used": use_auto,
            "n_rows_clustered": n_samples,
            "inertia": round(inertia_selected, 4),
            "silhouette_score": sil_selected,
            "calinski_harabasz": ch_selected,
            "k_comparison": k_comparison,
            "feature_importance": feature_importance,
            "available_plot_features": available_plot_features,
            "default_plot_x": default_plot_x,
            "default_plot_y": default_plot_y,
            "centroids_unscaled": centroids_unscaled,
            "cluster_profiles": cluster_profiles,
            "plot_points": plot_points,
            "distance_histogram": distance_histogram,
            "borderline_percentile": eff_pct,
            "borderline_threshold": round(borderline_threshold, 4),
            "borderline_count": int(is_borderline.sum()),
            "borderline_pct": round(float(is_borderline.mean() * 100), 2),
            "borderline_records": borderline_records,
            "borderline_truncated": int(is_borderline.sum()) > 250,
            "borderline_by_location": borderline_by_location,
            "cluster_by_location": cluster_by_location,
            "assignments_preview": assignments_full[:500],
            "assignments_truncated": n_samples > export_limit,
            "assignments_full": assignments_full,
            "used_numeric_cols": prep.used_numeric_cols,
            "used_categorical_cols": prep.used_categorical_cols,
            "log_transformed_cols": prep.log_transformed_cols,
            "feature_count_after_encoding": len(prep.feature_names),
            "dropped_cols": prep.dropped_cols,
            "imputed_counts": prep.imputed_counts,
            "scaling_method": prep.scaling_method,
            "random_state": random_state,
            "notes": notes,
            "interpretation_note": (
                "K-means groups records with similar scaled features into mathematical clusters "
                "and measures how far each record sits from its group center. Clusters are exploratory "
                "profiles—NOT confirmed ecological species categories or causes of population decline. "
                "Borderline records (farthest from their centroid) may reflect entry errors, extreme "
                "conditions, rare sightings, or unusual survey effort and should be reviewed manually."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 2. Possible decline screening (non-ML statistical temporal check)
# ---------------------------------------------------------------------------


def run_decline_screening(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    *,
    freq: str = "M",
    min_periods: int = MIN_PERIODS_FOR_DECLINE_SCREENING,
    species_filter: str | None = None,
    location_filter: str | None = None,
    decline_threshold_pct: float = 20.0,
) -> dict[str, Any]:
    """Screen repeated observations over time using non-ML summary stats & Spearman correlation."""
    if not mapping.species_col or mapping.species_col not in df.columns:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no species/taxon column is mapped.",
        }
    if not mapping.date_col or mapping.date_col not in df.columns:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no observation date/year column is mapped.",
        }

    parsed_dates = parse_dates_series(df, mapping.date_col)
    missing_dates = int(parsed_dates.isna().sum())
    yr_only = is_year_only_column(df, mapping.date_col)
    eff_freq = "Y" if yr_only else (freq if freq in {"M", "Q", "Y"} else "M")

    work = df.copy()
    work["_parsed_date"] = parsed_dates
    work = work.dropna(subset=["_parsed_date", mapping.species_col])

    if work.empty:
        return {
            "supported": False,
            "reason": "Decline screening unavailable: no valid rows remain with both species and parseable date.",
        }

    work["_period_obj"] = work["_parsed_date"].dt.to_period(eff_freq)
    distinct_periods_all = sorted(work["_period_obj"].unique())
    if len(distinct_periods_all) < 2:
        return {
            "supported": False,
            "reason": (
                "Decline screening unavailable: the dataset covers only a single time period "
                "(snapshot). Do not infer population decline from a single snapshot."
            ),
        }

    if species_filter and species_filter != "All":
        work = work[work[mapping.species_col].astype(str) == species_filter]
    if (
        location_filter
        and location_filter != "All"
        and mapping.location_col in work.columns
    ):
        work = work[work[mapping.location_col].astype(str) == location_filter]

    if work.empty:
        return {
            "supported": False,
            "reason": "No records match the selected species/location filters.",
        }

    has_count = bool(mapping.count_col and mapping.count_col in work.columns)
    if has_count:
        work["_metric"] = pd.to_numeric(work[mapping.count_col], errors="coerce")
        missing_counts = int(work["_metric"].isna().sum())
        work["_metric"] = work["_metric"].fillna(0.0)
        metric_unit = f"sum of '{mapping.count_col}'"
    else:
        missing_counts = 0
        work["_metric"] = 1.0
        metric_unit = (
            "number of observation records (sightings proxy, NOT individual abundance)"
        )

    has_effort = bool(mapping.effort_col and mapping.effort_col in work.columns)
    if has_effort:
        work["_effort"] = pd.to_numeric(work[mapping.effort_col], errors="coerce")
        positive_effort = work["_effort"].notna() & (work["_effort"] > 0)
        has_valid_effort = bool(positive_effort.any())
    else:
        has_valid_effort = False

    exact_dupes = int(df.duplicated().sum())
    dup_key_cols = [
        c
        for c in (mapping.species_col, mapping.date_col, mapping.location_col)
        if c and c in df.columns
    ]
    key_dupes = (
        int(df.duplicated(subset=dup_key_cols).sum())
        if len(dup_key_cols) >= 2
        else None
    )

    min_p = work["_period_obj"].min()
    max_p = work["_period_obj"].max()
    expected_range = pd.period_range(min_p, max_p, freq=eff_freq)
    observed_periods_set = set(work["_period_obj"].unique())
    missing_period_labels = [
        str(p) for p in expected_range if p not in observed_periods_set
    ]

    agg_overall = work.groupby("_period_obj").agg(
        total_value=("_metric", "sum"),
        record_count=("_metric", "size"),
        unique_species=(mapping.species_col, "nunique"),
    )
    if has_valid_effort:
        agg_overall["total_effort"] = work.groupby("_period_obj")["_effort"].sum()
        agg_overall["rate_per_effort"] = np.where(
            agg_overall["total_effort"] > 0,
            agg_overall["total_value"] / agg_overall["total_effort"],
            np.nan,
        )
    agg_overall = agg_overall.sort_index()
    overall_series = [
        {
            "period": str(p),
            "total_value": round(float(r["total_value"]), 3),
            "record_count": int(r["record_count"]),
            "unique_species": int(r["unique_species"]),
            "total_effort": (
                round(float(r["total_effort"]), 3)
                if has_valid_effort and pd.notna(r.get("total_effort"))
                else None
            ),
            "rate_per_effort": (
                round(float(r["rate_per_effort"]), 4)
                if has_valid_effort and pd.notna(r.get("rate_per_effort"))
                else None
            ),
        }
        for p, r in agg_overall.iterrows()
    ]

    if has_valid_effort:
        eff_series = agg_overall["total_effort"].dropna()
        eff_cv = (
            float(eff_series.std(ddof=0) / eff_series.mean())
            if len(eff_series) >= 2 and eff_series.mean() > 0
            else 0.0
        )
        effort_summary = {
            "effort_column": mapping.effort_col,
            "cv": round(eff_cv, 3),
            "uneven_effort_flag": bool(eff_cv >= 0.35),
            "note": (
                "Survey effort varies substantially across periods (CV ≥ 0.35); prefer inspecting "
                "effort-normalized rates alongside raw observations."
                if eff_cv >= 0.35
                else "Survey effort appears relatively consistent across observed periods."
            ),
        }
    else:
        rec_series = agg_overall["record_count"]
        rec_cv = (
            float(rec_series.std(ddof=0) / rec_series.mean())
            if len(rec_series) >= 2 and rec_series.mean() > 0
            else 0.0
        )
        effort_summary = {
            "effort_column": None,
            "cv": round(rec_cv, 3),
            "uneven_effort_flag": bool(rec_cv >= 0.35),
            "note": (
                "No survey effort column is mapped. Variation in record counts per period "
                f"(CV={round(rec_cv, 2)}) may reflect uneven sampling effort rather than true abundance change."
            ),
        }

    seasonality: list[dict[str, Any]] = []
    if not yr_only:
        work["_month"] = work["_parsed_date"].dt.month
        month_names = {
            1: "Jan",
            2: "Feb",
            3: "Mar",
            4: "Apr",
            5: "May",
            6: "Jun",
            7: "Jul",
            8: "Aug",
            9: "Sep",
            10: "Oct",
            11: "Nov",
            12: "Dec",
        }
        seas_grp = work.groupby("_month").agg(
            total_value=("_metric", "sum"),
            record_count=("_metric", "size"),
        )
        seasonality = [
            {
                "month_num": int(m),
                "month": month_names[int(m)],
                "total_value": round(float(r["total_value"]), 3),
                "record_count": int(r["record_count"]),
            }
            for m, r in seas_grp.sort_index().iterrows()
        ]

    group_dims = [mapping.species_col]
    has_loc = bool(mapping.location_col and mapping.location_col in work.columns)
    if has_loc:
        group_dims.append(mapping.location_col)  # type: ignore[arg-type]

    period_to_ord = {p: i for i, p in enumerate(expected_range)}

    def _screen_grouped(frame: pd.DataFrame, dims: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for keys, grp in frame.groupby(dims):
            if not isinstance(keys, tuple):
                keys = (keys,)
            p_agg = grp.groupby("_period_obj").agg(
                val=("_metric", "sum"),
                rec=("_metric", "size"),
            )
            if has_valid_effort:
                eff_agg = grp.groupby("_period_obj")["_effort"].sum()
                p_agg["eff"] = eff_agg
                p_agg["rate"] = np.where(
                    p_agg["eff"] > 0, p_agg["val"] / p_agg["eff"], np.nan
                )
                use_col = "rate" if p_agg["rate"].notna().sum() >= min_periods else "val"
            else:
                use_col = "val"

            p_agg = p_agg.sort_index().dropna(subset=[use_col])
            n_p = len(p_agg)
            y = p_agg[use_col].to_numpy(dtype=float)
            x = np.array([period_to_ord[p] for p in p_agg.index], dtype=float)

            entry: dict[str, Any] = {
                "species": str(keys[0]),
                "location": str(keys[1]) if len(keys) > 1 else "All locations",
                "periods_observed": int(n_p),
                "total_records": int(len(grp)),
                "metric_used": (
                    "effort-normalized rate" if use_col == "rate" else metric_unit
                ),
                "first_period": str(p_agg.index[0]) if n_p > 0 else None,
                "last_period": str(p_agg.index[-1]) if n_p > 0 else None,
            }
            if n_p < min_periods or np.all(y == y[0]):
                entry.update(
                    {
                        "early_mean": (
                            round(float(np.mean(y[: max(1, n_p // 2)])), 3)
                            if n_p
                            else None
                        ),
                        "late_mean": (
                            round(float(np.mean(y[max(0, n_p // 2) :])), 3)
                            if n_p
                            else None
                        ),
                        "pct_change_early_to_late": None,
                        "spearman_rho": None,
                        "spearman_p_value": None,
                        "signal_status": (
                            "Insufficient repeated periods"
                            if n_p < min_periods
                            else "Flat / no variation in observed values"
                        ),
                    }
                )
            else:
                mid = n_p // 2
                early_m = float(np.mean(y[:mid]))
                late_m = float(np.mean(y[mid:]))
                pct_chg = (
                    ((late_m - early_m) / early_m * 100.0) if early_m > 0 else None
                )
                rho, pval = stats.spearmanr(x, y)
                rho_val = None if np.isnan(rho) else float(rho)
                pval_val = None if np.isnan(pval) else float(pval)

                if (
                    pct_chg is not None
                    and pct_chg <= -abs(float(decline_threshold_pct))
                    and rho_val is not None
                    and rho_val <= -0.3
                ):
                    status = "Possible decline signal — priority for review"
                elif (
                    pct_chg is not None
                    and pct_chg <= -abs(float(decline_threshold_pct))
                ) or (rho_val is not None and rho_val <= -0.45):
                    status = "Mixed / uncertain downward signal"
                else:
                    status = "No clear downward signal in observed data"

                entry.update(
                    {
                        "early_mean": round(early_m, 3),
                        "late_mean": round(late_m, 3),
                        "pct_change_early_to_late": (
                            round(pct_chg, 2) if pct_chg is not None else None
                        ),
                        "spearman_rho": round(rho_val, 3) if rho_val is not None else None,
                        "spearman_p_value": (
                            round(pval_val, 4) if pval_val is not None else None
                        ),
                        "signal_status": status,
                    }
                )
            results.append(entry)

        priority_order = {
            "Possible decline signal — priority for review": 0,
            "Mixed / uncertain downward signal": 1,
            "No clear downward signal in observed data": 2,
            "Flat / no variation in observed values": 3,
            "Insufficient repeated periods": 4,
        }
        results.sort(
            key=lambda r: (
                priority_order.get(r["signal_status"], 9),
                (
                    r["pct_change_early_to_late"]
                    if r["pct_change_early_to_late"] is not None
                    else 9999.0
                ),
            )
        )
        return results

    species_signals = _screen_grouped(work, [mapping.species_col])
    species_location_signals = (
        _screen_grouped(work, group_dims)[:200] if has_loc else []
    )

    top_sp = (
        work[mapping.species_col].astype(str).value_counts().head(20).index.tolist()
    )
    sp_ts_df = (
        work[work[mapping.species_col].astype(str).isin(top_sp)]
        .groupby(["_period_obj", mapping.species_col])
        .agg(total_value=("_metric", "sum"), record_count=("_metric", "size"))
        .reset_index()
    )
    if has_valid_effort:
        sp_eff = (
            work[work[mapping.species_col].astype(str).isin(top_sp)]
            .groupby(["_period_obj", mapping.species_col])["_effort"]
            .sum()
            .reset_index()
        )
        sp_ts_df = sp_ts_df.merge(
            sp_eff, on=["_period_obj", mapping.species_col], how="left"
        )
        sp_ts_df["rate_per_effort"] = np.where(
            sp_ts_df["_effort"] > 0,
            sp_ts_df["total_value"] / sp_ts_df["_effort"],
            np.nan,
        )
    species_time_series = [
        {
            "period": str(r["_period_obj"]),
            "species": str(r[mapping.species_col]),
            "total_value": round(float(r["total_value"]), 3),
            "record_count": int(r["record_count"]),
            "rate_per_effort": (
                round(float(r["rate_per_effort"]), 4)
                if has_valid_effort and pd.notna(r.get("rate_per_effort"))
                else None
            ),
        }
        for _, r in sp_ts_df.sort_values("_period_obj").iterrows()
    ]

    all_species_options = sorted(
        df[mapping.species_col].dropna().astype(str).unique().tolist()
    )[:500]
    all_location_options = (
        sorted(df[mapping.location_col].dropna().astype(str).unique().tolist())[:500]
        if mapping.location_col and mapping.location_col in df.columns
        else []
    )

    warnings_list: list[str] = []
    if yr_only and freq in {"M", "Q"}:
        warnings_list.append(
            f"Date column '{mapping.date_col}' contains years only; automatically aggregated yearly ('Y')."
        )
    if missing_dates > 0:
        warnings_list.append(
            f"{missing_dates} row(s) had missing or unparseable dates and were excluded."
        )
    if missing_counts > 0:
        warnings_list.append(
            f"{missing_counts} row(s) had missing values in '{mapping.count_col}' (filled with 0 for sums)."
        )
    if missing_period_labels:
        warnings_list.append(
            f"{len(missing_period_labels)} calendar gap period(s) had zero records inside the span {min_p} to {max_p}."
        )
    if not has_valid_effort:
        warnings_list.append(
            "No usable survey effort column is available. Raw trend shifts may reflect sampling effort, detectability, or coverage."
        )

    return make_json_safe(
        {
            "supported": True,
            "observation_span": {"start": str(min_p), "end": str(max_p)},
            "granularity": eff_freq,
            "granularity_label": {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}[
                eff_freq
            ],
            "metric_unit": metric_unit,
            "has_count_column": has_count,
            "has_effort_normalization": has_valid_effort,
            "distinct_periods_observed": len(observed_periods_set),
            "expected_periods_in_span": len(expected_range),
            "data_quality": {
                "missing_or_invalid_dates": missing_dates,
                "missing_counts_filled_zero": missing_counts,
                "missing_period_gaps_count": len(missing_period_labels),
                "missing_period_gaps_sample": missing_period_labels[:24],
                "exact_duplicate_rows_in_dataset": exact_dupes,
                "species_date_location_duplicates": key_dupes,
                "effort_summary": effort_summary,
            },
            "overall_series": overall_series,
            "species_time_series": species_time_series,
            "seasonality": seasonality,
            "species_signals": species_signals,
            "species_location_signals": species_location_signals,
            "filter_options": {
                "species": all_species_options,
                "locations": all_location_options,
            },
            "warnings": warnings_list,
            "interpretation_note": (
                "Statistical screening only (not ML). Changes in reported observations over time "
                "can reflect survey effort, observer detectability, seasonal timing, site access, "
                "or reporting coverage—NOT only real population change. Labels such as "
                "'Possible decline signal — priority for review' identify candidates for follow-up "
                "ecological verification, NOT confirmed declines."
            ),
        }
    )


# ---------------------------------------------------------------------------
# 3. Domain presence detection helper
# ---------------------------------------------------------------------------


def _detect_present_domains(
    df: pd.DataFrame, mapping: ColumnMapping
) -> dict[str, bool]:
    """Detect plant, animal, or river/lake references strictly from populated columns/values."""
    populated_cols = [c for c in df.columns if df[c].notna().any()]
    text_samples = " ".join(c.lower() for c in populated_cols)
    for col in (
        mapping.category_col,
        mapping.species_col,
        mapping.location_col,
        *mapping.habitat_cols[:3],
    ):
        if col and col in df.columns and df[col].notna().any():
            vals = df[col].dropna().astype(str).head(500).str.lower()
            text_samples += " " + " ".join(vals.unique()[:40])

    has_plants = any(
        w in text_samples
        for w in (
            "plant",
            "flora",
            "tree",
            "shrub",
            "grass",
            "herb",
            "vascular",
            "plantae",
            "fern",
            "moss",
        )
    )
    has_animals = any(
        w in text_samples
        for w in (
            "animal",
            "bird",
            "mammal",
            "amphibian",
            "reptile",
            "fish",
            "insect",
            "fauna",
            "animalia",
            "aves",
        )
    )
    populated_water = [
        c
        for c in mapping.water_indicator_cols
        if c in df.columns and df[c].notna().any()
    ]
    has_water_bodies = bool(populated_water) or any(
        w in text_samples
        for w in (
            "river",
            "lake",
            "stream",
            "wetland",
            "pond",
            "marsh",
            "estuary",
            "waterbody",
        )
    )
    return {
        "has_plants": has_plants,
        "has_animals": has_animals,
        "has_water_bodies": has_water_bodies,
    }


# ---------------------------------------------------------------------------
# 4. Conservation-support brief (K-means centered)
# ---------------------------------------------------------------------------


def build_conservation_brief(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
) -> dict[str, Any]:
    """Generate cautious, data-linked observed summaries and specialist follow-up prompts."""
    observed_summaries: list[str] = []
    sites_to_monitor: list[dict[str, Any]] = []
    cluster_highlights: list[str] = []
    environmental_cooccurrences: list[str] = []
    specialist_questions: list[str] = []

    is_demo = bool(meta.get("is_synthetic_demo"))
    if is_demo:
        observed_summaries.append(
            "Dataset origin flag: SYNTHETIC DEMO DATA ONLY (load.csv). Summaries below illustrate "
            "application output structure and do NOT represent real biodiversity observations."
        )

    observed_summaries.append(
        f"Loaded {len(df):,} record(s) across {len(df.columns)} column(s)."
    )
    if mapping.species_col and mapping.species_col in df.columns:
        observed_summaries.append(
            f"{df[mapping.species_col].nunique(dropna=True):,} distinct value(s) in mapped species column '{mapping.species_col}'."
        )
    if mapping.location_col and mapping.location_col in df.columns:
        observed_summaries.append(
            f"{df[mapping.location_col].nunique(dropna=True):,} distinct value(s) in mapped location column '{mapping.location_col}'."
        )

    domain_flags = _detect_present_domains(df, mapping)

    # Incorporate K-means results (sole ML engine)
    km = cached_results.get("kmeans")
    if km and km.get("supported"):
        observed_summaries.append(
            f"K-means clustering ({km['algorithm']}, "
            f"{'auto-selected' if km.get('auto_k_used') else 'manual'} k={km['n_clusters']}) "
            f"grouped {km['n_rows_clustered']:,} {km['unit_description']} "
            f"(silhouette={km.get('silhouette_score')}, Calinski-Harabasz={km.get('calinski_harabasz')})."
        )
        top_feats = [
            f"{f['feature']} ({f['separation_pct']}%)"
            for f in (km.get("feature_importance") or [])[:4]
        ]
        if top_feats:
            observed_summaries.append(
                "Strongest features separating K-means groups (between-cluster variance share): "
                + ", ".join(top_feats)
                + "."
            )
        observed_summaries.append(
            f"Centroid-distance check flagged {km['borderline_count']:,} record(s) "
            f"({km['borderline_pct']}%) at or above the {km['borderline_percentile']:.0f}th percentile "
            "distance from their assigned cluster center (borderline records for review)."
        )

        env_cols = [
            c for c in mapping.habitat_cols if c in km.get("used_numeric_cols", [])
        ]
        for prof in km.get("cluster_profiles") or []:
            cluster_highlights.append(
                f"{prof['cluster_name']} — {prof['count']:,} records ({prof['share_pct']}%), "
                f"{prof['borderline_count']} borderline record(s)."
            )
            if env_cols:
                vals = [
                    f"{c} median={_fmt_num(prof['numeric_medians'].get(c))}"
                    for c in env_cols[:4]
                    if prof["numeric_medians"].get(c) is not None
                ]
                if vals:
                    environmental_cooccurrences.append(
                        f"{prof['cluster_name']}: " + ", ".join(vals)
                    )

        for loc_row in (km.get("borderline_by_location") or [])[:4]:
            if loc_row["borderline_rows"] > 0:
                sites_to_monitor.append(
                    {
                        "site": loc_row["location"],
                        "reason": (
                            f"{loc_row['borderline_rows']} of {loc_row['total_rows']} record(s) "
                            f"({loc_row['borderline_pct']}%) sit farthest from their K-means center "
                            f"(dominant group: {loc_row['dominant_cluster_name']})."
                        ),
                        "source_analysis": "K-means centroid distance",
                    }
                )
        if km.get("borderline_records"):
            specialist_questions.append(
                "Do borderline records far from their K-means cluster centers reflect entry/sensor errors, extreme weather, rare sightings, or distinct microhabitats not yet sampled enough?"
            )
        if km.get("silhouette_score") is not None and km["silhouette_score"] < 0.35:
            specialist_questions.append(
                f"Cluster separation is modest (silhouette={km['silhouette_score']}). Are observations spread along a smooth environmental gradient rather than sharp groups?"
            )

    # Incorporate statistical decline screening (non-ML)
    trends = cached_results.get("trends")
    if trends and trends.get("supported"):
        flagged_sp = [
            s
            for s in (trends.get("species_signals") or [])
            if "Possible decline signal" in s.get("signal_status", "")
        ]
        observed_summaries.append(
            f"Statistical temporal screening ({trends['granularity_label']}, unit: {trends['metric_unit']}) "
            f"identified {len(flagged_sp)} species series with a possible decline signal requiring review."
        )
        for s in flagged_sp[:5]:
            cluster_highlights.append(
                f"Species '{s['species']}': {s['signal_status']} "
                f"(early→late mean change: {s['pct_change_early_to_late']}%, Spearman rho={s['spearman_rho']}, "
                f"{s['periods_observed']} observed periods)."
            )
        for sl in (trends.get("species_location_signals") or [])[:5]:
            if "Possible decline signal" in sl.get("signal_status", ""):
                sites_to_monitor.append(
                    {
                        "site": sl["location"],
                        "reason": (
                            f"Species '{sl['species']}' showed a possible decline signal "
                            f"({sl['pct_change_early_to_late']}% early→late change across {sl['periods_observed']} periods)."
                        ),
                        "source_analysis": "Statistical trend screening",
                    }
                )
        if not trends.get("has_effort_normalization"):
            specialist_questions.append(
                "Could the observed temporal shifts be explained by uneven survey effort, weather during visits, or changes in observer coverage rather than population change?"
            )
        if trends.get("data_quality", {}).get("missing_period_gaps_count", 0) > 0:
            specialist_questions.append(
                f"Why were {trends['data_quality']['missing_period_gaps_count']} period(s) missing between {trends['observation_span']['start']} and {trends['observation_span']['end']}—were surveys not conducted or were records not submitted?"
            )
    elif trends and not trends.get("supported"):
        observed_summaries.append(f"Decline screening status: {trends.get('reason')}")

    # Water environmental indicators (ONLY if mapped/populated)
    if mapping.water_indicator_cols:
        water_stats = []
        for col in mapping.water_indicator_cols[:5]:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if not s.empty:
                    water_stats.append(
                        f"{col}: median {round(float(s.median()), 3)} (range {round(float(s.min()), 3)}–{round(float(s.max()), 3)})"
                    )
        if water_stats:
            environmental_cooccurrences.append(
                "Water-related environmental indicators (NOT pass/fail water-quality targets): "
                + "; ".join(water_stats)
            )
            specialist_questions.append(
                "Do local hydrological references or regulatory thresholds provide context for the observed water-indicator ranges, and were measurements taken with calibrated instruments?"
            )

    # Habitat columns summary (ONLY if populated)
    non_water_hab = [
        c for c in mapping.habitat_cols if c not in mapping.water_indicator_cols
    ]
    if non_water_hab:
        hab_notes = []
        for col in non_water_hab[:5]:
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if not s.empty:
                        hab_notes.append(f"{col}: median {round(float(s.median()), 3)}")
                else:
                    top_val = (
                        df[col].dropna().astype(str).value_counts().head(2).index.tolist()
                    )
                    if top_val:
                        hab_notes.append(
                            f"{col}: most frequent values {', '.join(top_val)}"
                        )
        if hab_notes:
            environmental_cooccurrences.append(
                "Habitat/environmental measurements co-occurring with records: "
                + "; ".join(hab_notes)
            )

    if domain_flags["has_plants"]:
        specialist_questions.append(
            "For plant observations present in the dataset, did timing of surveys match flowering/growth seasons that affect detectability?"
        )
    if domain_flags["has_animals"]:
        specialist_questions.append(
            "For animal observations present in the dataset, could migration, breeding seasonality, or time-of-day sampling bias account for count variation?"
        )
    if domain_flags["has_water_bodies"]:
        specialist_questions.append(
            "For river/lake/wetland observations present in the dataset, were flow conditions, turbidity, or seasonal water levels recorded alongside sightings?"
        )

    if not specialist_questions:
        specialist_questions.append(
            "Which standardized survey protocol (repeated site visits, fixed effort, detection logs) would best turn these exploratory cluster groups into a credible monitoring baseline?"
        )

    suggested_actions: list[str] = []
    if sites_to_monitor:
        suggested_actions.append(
            "Prioritize data-quality verification and targeted repeat surveys at the flagged sites above using consistent effort."
        )
    else:
        suggested_actions.append(
            "Run K-means Clustering (and Decline Screening when multi-period dates exist) to populate cluster zones and review priorities."
        )
    if mapping.effort_col is None:
        suggested_actions.append(
            "Record explicit survey effort (e.g., observer hours, transect length, trap nights) in future monitoring logs."
        )
    suggested_actions.append(
        "Cross-check duplicate records, missing dates, and borderline K-means records with original field sheets before making management decisions."
    )

    return make_json_safe(
        {
            "is_synthetic_demo": is_demo,
            "analyses_included": sorted(
                k
                for k, v in cached_results.items()
                if isinstance(v, dict) and v.get("supported")
            ),
            "domains_detected_in_data": domain_flags,
            "observed_data_summaries": observed_summaries,
            "sites_to_monitor_candidates": sites_to_monitor[:12],
            "cluster_highlights": cluster_highlights[:12],
            "environmental_cooccurrences": environmental_cooccurrences,
            "suggested_follow_up_actions": suggested_actions,
            "specialist_questions": specialist_questions,
            "limitations": [
                "K-means clustering (the sole ML algorithm in this app) finds mathematical groups and distances to cluster centers; it does NOT prove population decline or identify causes.",
                "This tool does NOT guarantee species recovery, recommend legal interventions, or replace expert ecological field assessment.",
                "Water-related measurements are treated purely as environmental indicators unless the dataset defines an explicit water-quality target.",
            ],
        }
    )


# ---------------------------------------------------------------------------
# 5. Plain-English summary (K-means profiles + borderline records)
# ---------------------------------------------------------------------------


def build_simple_summary(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
) -> dict[str, Any]:
    """Build a plain-English summary highlighting K-means habitat/monitoring groups,
    species/places needing review first, and cautious conservation steps."""
    is_demo = bool(meta.get("is_synthetic_demo"))
    domains = _detect_present_domains(df, mapping)

    total_rows = int(len(df))
    n_species = (
        int(df[mapping.species_col].nunique(dropna=True))
        if mapping.species_col and mapping.species_col in df.columns
        else None
    )
    n_locations = (
        int(df[mapping.location_col].nunique(dropna=True))
        if mapping.location_col and mapping.location_col in df.columns
        else None
    )

    date_span_text = "No date column mapped"
    if mapping.date_col and mapping.date_col in df.columns:
        parsed = parse_dates_series(df, mapping.date_col).dropna()
        if not parsed.empty:
            date_span_text = (
                f"{parsed.min().strftime('%Y-%m-%d')} to {parsed.max().strftime('%Y-%m-%d')}"
            )

    trends = cached_results.get("trends")
    can_check_decline = bool(trends and trends.get("supported"))
    if can_check_decline:
        decline_msg = (
            f"Yes (statistical screening) — data covers {trends['observation_span']['start']} "
            f"to {trends['observation_span']['end']} ({trends['distinct_periods_observed']} "
            f"{trends['granularity_label'].lower()} period(s)). Still requires expert review."
        )
    elif trends:
        decline_msg = f"No — {trends.get('reason', 'repeated observations over time are missing.')}"
    else:
        decline_msg = "Not yet checked — open Possible Decline Screening if dates span multiple periods."

    km = cached_results.get("kmeans")
    cluster_overview: list[dict[str, Any]] = []
    if km and km.get("supported"):
        for prof in km.get("cluster_profiles", []):
            top_sp = ""
            if mapping.species_col and mapping.species_col in prof.get("top_categories", {}):
                items = prof["top_categories"][mapping.species_col]
                top_sp = ", ".join(x["value"] for x in items[:2])
            top_loc = ""
            if mapping.location_col and mapping.location_col in prof.get("top_categories", {}):
                items = prof["top_categories"][mapping.location_col]
                top_loc = ", ".join(x["value"] for x in items[:2])
            cluster_overview.append(
                {
                    "group": prof["cluster_name"],
                    "records": prof["count"],
                    "share_pct": prof["share_pct"],
                    "borderline_records": prof["borderline_count"],
                    "top_species": top_sp or "—",
                    "top_locations": top_loc or "—",
                }
            )

    if is_demo:
        headline = (
            "DEMO DATA ONLY (load.csv): Showing an example of K-means habitat groups, "
            "borderline records, and environment actions. Do NOT use demo names as real findings."
        )
    elif can_check_decline:
        headline = (
            "K-means grouped your records into clear profiles, and multi-period dates allow "
            "statistical trend screening. Below are the groups, species, and sites to check first."
        )
    else:
        headline = (
            f"Your dataset covers {date_span_text}, so it cannot prove which species are declining yet. "
            "Below are the K-means groups discovered, records farthest from their group center, and rarely seen species to check first."
        )

    # 1. Species needing attention first
    species_attention: list[dict[str, Any]] = []
    seen_species: set[str] = set()

    if can_check_decline:
        for sig in trends.get("species_signals", []):
            status = sig.get("signal_status", "")
            if "Possible decline signal" in status or "Mixed / uncertain" in status:
                sp = str(sig["species"])
                if sp in seen_species:
                    continue
                seen_species.add(sp)
                is_possible = "Possible decline signal" in status
                species_attention.append(
                    {
                        "species": sp,
                        "status_label": (
                            "Check first (possible drop)"
                            if is_possible
                            else "Watch closely (uncertain drop)"
                        ),
                        "observed_evidence": (
                            f"Reported observations changed by {sig['pct_change_early_to_late']}% "
                            f"from earlier to later periods ({sig['periods_observed']} periods, "
                            f"metric: {sig['metric_used']})."
                        ),
                        "suggested_action": (
                            "Repeat surveys at the same sites with fixed time/effort, check habitat "
                            "changes, and ask a local biologist to verify whether counts reflect a real drop."
                        ),
                    }
                )

    if km and km.get("supported") and mapping.species_col:
        sp_b_counts: dict[str, int] = {}
        for row in km.get("borderline_records", []):
            sp_val = row.get(mapping.species_col)
            if sp_val is not None and str(sp_val).strip():
                k_sp = str(sp_val)
                sp_b_counts[k_sp] = sp_b_counts.get(k_sp, 0) + 1
        for sp_k, cnt in sorted(sp_b_counts.items(), key=lambda x: -x[1])[:6]:
            if sp_k in seen_species:
                continue
            seen_species.add(sp_k)
            species_attention.append(
                {
                    "species": sp_k,
                    "status_label": "Borderline K-means records — review",
                    "observed_evidence": (
                        f"{cnt} record(s) sat far from their assigned K-means cluster center."
                    ),
                    "suggested_action": (
                        "Check field notes, counts, and environmental readings for typos or unusual local conditions."
                    ),
                }
            )

    if mapping.species_col and mapping.species_col in df.columns:
        sp_counts = df[mapping.species_col].dropna().astype(str).value_counts()
        rare_in_sample = sp_counts[sp_counts <= 2].sort_index().head(10)
        slots_left = max(0, 12 - len(species_attention))
        for sp_name, cnt in rare_in_sample.iloc[:slots_left].items():
            if sp_name in seen_species:
                continue
            seen_species.add(sp_name)
            loc_hint = ""
            if mapping.location_col and mapping.location_col in df.columns:
                locs = (
                    df.loc[
                        df[mapping.species_col].astype(str) == sp_name,
                        mapping.location_col,
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()[:2]
                )
                if locs:
                    loc_hint = f" (seen in {', '.join(locs)})"
            species_attention.append(
                {
                    "species": sp_name,
                    "status_label": "Very few records — check status",
                    "observed_evidence": f"Only {int(cnt)} record(s) in this dataset{loc_hint}.",
                    "suggested_action": (
                        "Do targeted follow-up searches in the same habitat group to see if this species is truly rare or under-recorded."
                    ),
                }
            )

    # 2. Places to check first
    locations_attention: list[dict[str, Any]] = []
    seen_locs: set[str] = set()

    if can_check_decline:
        for sl in trends.get("species_location_signals", [])[:5]:
            if "Possible decline signal" in sl.get("signal_status", ""):
                loc = str(sl["location"])
                if loc in seen_locs:
                    continue
                seen_locs.add(loc)
                locations_attention.append(
                    {
                        "location": loc,
                        "status_label": "Priority site to re-survey",
                        "observed_evidence": (
                            f"{sl['species']} showed a {sl['pct_change_early_to_late']}% early→late "
                            f"change across {sl['periods_observed']} periods."
                        ),
                    }
                )

    if km and km.get("supported"):
        for loc_row in (km.get("borderline_by_location") or [])[:4]:
            loc = str(loc_row["location"])
            if loc in seen_locs or loc_row["borderline_rows"] == 0:
                continue
            seen_locs.add(loc)
            locations_attention.append(
                {
                    "location": loc,
                    "status_label": "Site with borderline records",
                    "observed_evidence": (
                        f"{loc_row['borderline_rows']} of {loc_row['total_rows']} record(s) "
                        f"({loc_row['borderline_pct']}%) sit farthest from their K-means center "
                        f"(main group: {loc_row['dominant_cluster_name']})."
                    ),
                }
            )

    if mapping.location_col and mapping.location_col in df.columns:
        if "n_issues" in df.columns and pd.api.types.is_numeric_dtype(df["n_issues"]):
            issue_grp = (
                df.dropna(subset=[mapping.location_col])
                .groupby(mapping.location_col)
                .agg(records=("n_issues", "size"), avg_issues=("n_issues", "mean"))
            )
            issue_grp = (
                issue_grp[issue_grp["records"] >= 20]
                .sort_values("avg_issues", ascending=False)
                .head(5)
            )
            for loc, r in issue_grp.iterrows():
                loc_s = str(loc)
                if loc_s in seen_locs:
                    continue
                seen_locs.add(loc_s)
                locations_attention.append(
                    {
                        "location": loc_s,
                        "status_label": "Needs better field records",
                        "observed_evidence": (
                            f"Average {round(float(r['avg_issues']), 2)} data-quality issue flag(s) "
                            f"per record across {int(r['records'])} records."
                        ),
                    }
                )
        elif len(locations_attention) < 4:
            loc_counts = (
                df[mapping.location_col].dropna().astype(str).value_counts().tail(5)
            )
            for loc_s, cnt in loc_counts.items():
                if loc_s in seen_locs:
                    continue
                seen_locs.add(loc_s)
                locations_attention.append(
                    {
                        "location": loc_s,
                        "status_label": "Low survey coverage",
                        "observed_evidence": f"Only {int(cnt)} record(s) logged at this location.",
                    }
                )

    # 3. Practical environment & monitoring steps
    env_actions: list[dict[str, str]] = [
        {
            "area": "Better Monitoring (Most Important First Step)",
            "action": "Visit the same sites regularly (monthly or seasonally) and record species, counts, date, GPS location, and hours spent searching.",
            "why": "Without repeated visits and search-time logs, it is impossible to tell if a species is truly declining or just missed during surveys.",
        },
        {
            "area": "Review K-means Borderline Records",
            "action": "Double-check borderline records (far from their cluster center) and low-record species with local naturalists before planning interventions.",
            "why": "Records far from their group center often reveal typos, sensor glitches, or rare habitat events worth verifying early.",
        },
    ]

    if domains["has_plants"]:
        env_actions.append(
            {
                "area": "Plants & Native Vegetation",
                "action": "Protect intact native plant patches, reduce invasive weed spread, avoid unnecessary clearing/burning, and time plant surveys to flowering or growing seasons.",
                "why": "Your dataset includes plant records. Native vegetation provides food and shelter across the whole local ecosystem.",
            }
        )

    if domains["has_animals"]:
        env_actions.append(
            {
                "area": "Wildlife & Animal Habitats",
                "action": "Preserve connected habitat corridors, limit disturbance near breeding/nesting areas, reduce chemical/pesticide runoff, and manage stray/predator pressure only with expert guidance.",
                "why": "Your dataset includes animal records. Reducing fragmentation and disturbance helps wildlife move, feed, and reproduce safely.",
            }
        )

    if domains["has_water_bodies"] and any(
        c in df.columns and df[c].notna().any() for c in mapping.water_indicator_cols
    ):
        env_actions.append(
            {
                "area": "Water & Wetland Protection",
                "action": "Keep vegetated buffer strips along banks, prevent sewage/plastic/fertilizer runoff, and monitor water indicators (like pH, oxygen, and turbidity) consistently over time.",
                "why": "Your dataset includes populated water-related indicator columns. Treat them as early warning indicators—compare against local official water standards.",
            }
        )
    elif mapping.habitat_cols:
        populated_hab = [
            c for c in mapping.habitat_cols if c in df.columns and df[c].notna().any()
        ]
        if populated_hab:
            env_actions.append(
                {
                    "area": "Habitat Measurements",
                    "action": f"Continue logging environmental measurements ({', '.join(populated_hab[:4])}) alongside every species sighting and keep sensors calibrated.",
                    "why": "Consistent habitat data lets future teams spot environmental stress early.",
                }
            )

    env_actions.append(
        {
            "area": "Community & Local Stewardship",
            "action": "Share verified findings with local conservation groups, park rangers, or community citizen-science programs to expand year-round coverage.",
            "why": "Consistent local stewardship protects habitats and creates long-term data that can actually confirm whether recovery efforts work.",
        }
    )

    limitations_simple = [
        "K-means groups similar data points—it CANNOT prove a species population is declining on its own.",
        "The suggested actions are general conservation best practices to investigate; they do NOT guarantee species recovery.",
        "Always check priorities with a local ecologist or wildlife authority before taking field management action.",
    ]

    return make_json_safe(
        {
            "is_synthetic_demo": is_demo,
            "headline": headline,
            "quick_stats": {
                "total_records": total_rows,
                "species_count": n_species,
                "location_count": n_locations,
                "date_span": date_span_text,
                "k_clusters": km["n_clusters"] if (km and km.get("supported")) else None,
                "borderline_count": (
                    km["borderline_count"] if (km and km.get("supported")) else None
                ),
                "can_check_decline": can_check_decline,
                "decline_check_message": decline_msg,
                "analyses_included": sorted(
                    k
                    for k, v in cached_results.items()
                    if isinstance(v, dict) and v.get("supported")
                ),
            },
            "cluster_overview": cluster_overview,
            "domains_detected_in_data": domains,
            "species_needing_attention": species_attention,
            "locations_to_check": locations_attention,
            "environment_actions": env_actions,
            "limitations_simple": limitations_simple,
        }
    )


# ---------------------------------------------------------------------------
# 6. Region-based monitoring priority dashboard (wired directly to K-means)
# ---------------------------------------------------------------------------


def build_regional_dashboard(
    df: pd.DataFrame,
    meta: dict[str, Any],
    mapping: ColumnMapping,
    cached_results: dict[str, Any],
    *,
    region_col: str | None = None,
    region_filter: str | None = None,
    kingdom_filter: str | None = None,
    cluster_filter: str | None = None,
    forest_only: bool = False,
    max_map_points: int = 3500,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Compute regional biodiversity summaries tightly integrated with K-means cluster zones
    and centroid-distance borderline counts."""
    is_demo = bool(meta.get("is_synthetic_demo"))

    preferred_region_cols = [
        "region",
        "subregion",
        "continent_name",
        "country",
        "stateProvince",
        "location",
        "habitat_type",
    ]
    available_region_cols: list[str] = []
    for c in preferred_region_cols:
        if c in df.columns and df[c].notna().any() and c not in available_region_cols:
            available_region_cols.append(c)
    if (
        mapping.location_col
        and mapping.location_col in df.columns
        and df[mapping.location_col].notna().any()
        and mapping.location_col not in available_region_cols
    ):
        available_region_cols.append(mapping.location_col)

    if not available_region_cols:
        return make_json_safe(
            {
                "supported": False,
                "reason": (
                    "No populated region or location column was found in this dataset. "
                    "Map a Location / Site column in Overview & Mapping."
                ),
            }
        )

    chosen_region_col = (
        region_col
        if (region_col and region_col in available_region_cols)
        else available_region_cols[0]
    )

    forest_col: str | None = None
    forest_row_count = 0
    for c in df.columns:
        cl = c.lower()
        if any(
            k in cl for k in ("habitat", "biome", "ecosystem", "land_cover", "forest")
        ):
            if df[c].notna().any():
                hits = int(
                    df[c].dropna().astype(str).str.lower().str.contains("forest").sum()
                )
                if hits > 0:
                    forest_col = c
                    forest_row_count = hits
                    break

    forest_filter_applied = False
    forest_notice = (
        f"Dedicated habitat/biome column '{forest_col}' found with {forest_row_count:,} row(s) matching 'forest'."
        if forest_col
        else (
            "No habitat/forest-cover column exists in this dataset, so forest species cannot be "
            "isolated reliably. Showing all recorded species and taxonomic groups."
        )
    )

    # Pull K-means clustering results
    km = cached_results.get("kmeans")
    has_kmeans = bool(km and km.get("supported"))
    km_loc_lookup: dict[str, dict[str, Any]] = (
        km.get("cluster_by_location", {}) if has_kmeans else {}
    )
    available_clusters: list[str] = (
        [p["cluster_name"] for p in km.get("cluster_profiles", [])] if has_kmeans else []
    )

    # Map row indices -> K-means cluster when observation-level assignments cover the dataset
    row_cluster_map: dict[int, str] = {}
    if has_kmeans and km.get("unit") == "observations":
        for rec in km.get("assignments_full", []):
            row_cluster_map[int(rec["row_index"])] = str(rec["cluster_name"])
        for rec in km.get("plot_points", []):
            row_cluster_map[int(rec["row_index"])] = str(rec["cluster_name"])

    work = df.copy()
    if has_kmeans:
        if row_cluster_map and len(row_cluster_map) >= int(0.8 * len(work)):
            work["_km_cluster"] = work.index.map(row_cluster_map)
        elif (
            km_loc_lookup
            and mapping.location_col
            and mapping.location_col in work.columns
        ):
            loc_to_name = {
                k: v["dominant_cluster_name"] for k, v in km_loc_lookup.items()
            }
            work["_km_cluster"] = work[mapping.location_col].astype(str).map(loc_to_name)
        else:
            work["_km_cluster"] = np.nan
    else:
        work["_km_cluster"] = np.nan

    if forest_only and forest_col:
        mask = work[forest_col].fillna("").astype(str).str.lower().str.contains("forest")
        work = work[mask].copy()
        forest_filter_applied = True

    group_col: str | None = None
    for cand in ("kingdom", mapping.category_col, "class"):
        if cand and cand in df.columns and df[cand].notna().any():
            group_col = cand
            break

    available_groups: list[str] = (
        sorted(work[group_col].dropna().astype(str).value_counts().head(20).index.tolist())
        if group_col
        else []
    )
    if (
        kingdom_filter
        and kingdom_filter != "All"
        and group_col
        and group_col in work.columns
    ):
        work = work[work[group_col].astype(str) == kingdom_filter].copy()

    if cluster_filter and cluster_filter != "All" and has_kmeans:
        if work["_km_cluster"].notna().any():
            work = work[work["_km_cluster"].astype(str) == cluster_filter].copy()

    available_regions = sorted(
        df[chosen_region_col].dropna().astype(str).unique().tolist()
    )[:150]
    work = work.dropna(subset=[chosen_region_col])

    if work.empty:
        return make_json_safe(
            {
                "supported": False,
                "reason": "No records match the active filters (region/group/cluster/forest).",
            }
        )

    sp_col = (
        mapping.species_col
        if (mapping.species_col and mapping.species_col in work.columns)
        else None
    )
    has_issues = "n_issues" in work.columns and pd.api.types.is_numeric_dtype(
        work["n_issues"]
    )
    has_lat_lon = bool(
        mapping.lat_col
        and mapping.lon_col
        and mapping.lat_col in work.columns
        and mapping.lon_col in work.columns
    )
    has_class = "class" in work.columns and work["class"].notna().any()

    # Optional non-ML temporal trend signals
    trends = cached_results.get("trends")
    can_check_decline = bool(trends and trends.get("supported"))
    decline_species_set: set[str] = set()
    if can_check_decline:
        for sig in trends.get("species_signals", []):
            if "Possible decline signal" in sig.get("signal_status", ""):
                decline_species_set.add(str(sig["species"]))

    date_span_text = "No date column mapped"
    if mapping.date_col and mapping.date_col in work.columns:
        parsed_dt = parse_dates_series(work, mapping.date_col).dropna()
        if not parsed_dt.empty:
            date_span_text = f"{parsed_dt.min().strftime('%Y-%m-%d')} to {parsed_dt.max().strftime('%Y-%m-%d')}"

    max_avg_issues = 0.0
    if has_issues:
        tmp_iss = work.groupby(chosen_region_col)["n_issues"].mean()
        max_avg_issues = (
            float(tmp_iss.max())
            if not tmp_iss.empty and float(tmp_iss.max()) > 0
            else 0.0
        )

    # Determine borderline count per region via exact K-means location summary (or row map)
    region_rows: list[dict[str, Any]] = []
    for reg_name, grp in work.groupby(chosen_region_col):
        reg_str = str(reg_name)
        n_rec = int(len(grp))
        if sp_col:
            sp_vc = grp[sp_col].dropna().astype(str).value_counts()
            n_sp = int(len(sp_vc))
            low_sp_cnt = int((sp_vc <= 2).sum())
            low_sp_pct = round((low_sp_cnt / n_sp) * 100, 1) if n_sp > 0 else 0.0
            decline_hits = int(sum(1 for s in sp_vc.index if s in decline_species_set))
            decline_pct = round((decline_hits / n_sp) * 100, 1) if n_sp > 0 else 0.0
        else:
            n_sp = 0
            low_sp_cnt = 0
            low_sp_pct = 0.0
            decline_hits = 0
            decline_pct = 0.0

        avg_iss = round(float(grp["n_issues"].mean()), 2) if has_issues else None
        miss_coord_pct = (
            round(
                float((grp[mapping.lat_col].isna() | grp[mapping.lon_col].isna()).mean() * 100),
                1,
            )
            if has_lat_lon
            else None
        )

        # K-means cluster & borderline metrics per region
        dom_cluster_name: str | None = None
        borderline_cnt: int | None = None
        borderline_pct: float | None = None
        if has_kmeans:
            if grp["_km_cluster"].notna().any():
                dom_cluster_name = str(
                    grp["_km_cluster"].dropna().astype(str).value_counts().index[0]
                )
            if chosen_region_col == mapping.location_col and reg_str in km_loc_lookup:
                borderline_cnt = int(km_loc_lookup[reg_str]["borderline_rows"])
                borderline_pct = float(km_loc_lookup[reg_str]["borderline_pct"])
            elif mapping.location_col and mapping.location_col in grp.columns and km_loc_lookup:
                locs_in_reg = grp[mapping.location_col].dropna().astype(str).unique()
                tot_c = sum(
                    km_loc_lookup[l]["total_clustered_rows"]
                    for l in locs_in_reg
                    if l in km_loc_lookup
                )
                b_c = sum(
                    km_loc_lookup[l]["borderline_rows"]
                    for l in locs_in_reg
                    if l in km_loc_lookup
                )
                if tot_c > 0:
                    borderline_cnt = int(b_c)
                    borderline_pct = round((b_c / tot_c) * 100, 1)

        # Transparent exploratory monitoring priority index (0-100) — NOT IUCN status
        weights_used: list[tuple[float, float]] = []
        if sp_col:
            weights_used.append((0.35 if can_check_decline else 0.45, low_sp_pct))
        if borderline_pct is not None:
            weights_used.append((0.20, min(100.0, borderline_pct * 3.0)))
        if has_issues and max_avg_issues > 0 and avg_iss is not None:
            weights_used.append((0.20, (avg_iss / max_avg_issues) * 100.0))
        if has_lat_lon and miss_coord_pct is not None:
            weights_used.append((0.15, min(100.0, miss_coord_pct)))
        if can_check_decline:
            weights_used.append((0.35, min(100.0, decline_pct * 2.5)))

        total_w = sum(w for w, _ in weights_used)
        priority_score = (
            round(sum(w * v for w, v in weights_used) / total_w, 1)
            if total_w > 0
            else 0.0
        )

        if priority_score >= 60:
            tier = "High review priority"
        elif priority_score >= 35:
            tier = "Moderate review priority"
        else:
            tier = "Lower review priority"

        top_group = None
        if group_col:
            vc_g = grp[group_col].dropna().astype(str).value_counts()
            if not vc_g.empty:
                top_group = f"{vc_g.index[0]} ({round(vc_g.iloc[0] / n_rec * 100, 1)}%)"

        region_rows.append(
            {
                "region": reg_str,
                "records": n_rec,
                "species_richness": n_sp,
                "low_record_species": low_sp_cnt,
                "low_record_pct": low_sp_pct,
                "dominant_cluster": dom_cluster_name,
                "borderline_records": borderline_cnt,
                "borderline_pct": borderline_pct,
                "decline_signal_species": decline_hits if can_check_decline else None,
                "avg_issues": avg_iss,
                "missing_coord_pct": miss_coord_pct,
                "top_group": top_group,
                "priority_index": priority_score,
                "priority_tier": tier,
            }
        )

    region_rows.sort(key=lambda r: (-r["priority_index"], -r["low_record_species"]))

    detail_df = work
    selected_region_label = "All regions"
    if region_filter and region_filter != "All":
        cand_df = work[work[chosen_region_col].astype(str) == region_filter]
        if not cand_df.empty:
            detail_df = cand_df
            selected_region_label = region_filter

    # Top-50 priority species (vectorized)
    priority_species: list[dict[str, Any]] = []
    if sp_col:
        sp_valid = detail_df.dropna(subset=[sp_col])
        sp_grp = sp_valid.groupby(sp_col, sort=False)
        agg_spec: dict[str, Any] = {"records": (sp_col, "size")}
        if has_issues:
            agg_spec["avg_issues"] = ("n_issues", "mean")
        sp_tbl = sp_grp.agg(**agg_spec).reset_index()
        sp_tbl["_decline_flag"] = sp_tbl[sp_col].astype(str).isin(decline_species_set)
        sort_cols = ["_decline_flag", "records"]
        sort_asc = [False, True]
        if has_issues:
            sort_cols.append("avg_issues")
            sort_asc.append(False)
        sp_tbl = sp_tbl.sort_values(sort_cols, ascending=sort_asc).head(50)

        top_50_names = sp_tbl[sp_col].tolist()
        top_50_rows = sp_valid[sp_valid[sp_col].isin(top_50_names)]
        top_reg_map: dict[Any, str] = {}
        top_grp_map: dict[Any, str] = {}
        top_cls_map: dict[Any, str] = {}
        top_km_map: dict[Any, str] = {}
        if chosen_region_col != sp_col:
            rc = (
                top_50_rows.groupby([sp_col, chosen_region_col], sort=False)
                .size()
                .reset_index(name="_n")
                .sort_values("_n", ascending=False)
                .drop_duplicates(subset=[sp_col])
            )
            top_reg_map = dict(zip(rc[sp_col], rc[chosen_region_col].astype(str)))
        if group_col and group_col != sp_col:
            gc = (
                top_50_rows.dropna(subset=[group_col])
                .groupby([sp_col, group_col], sort=False)
                .size()
                .reset_index(name="_n")
                .sort_values("_n", ascending=False)
                .drop_duplicates(subset=[sp_col])
            )
            top_grp_map = dict(zip(gc[sp_col], gc[group_col].astype(str)))
        if has_class and group_col != "class":
            cc = (
                top_50_rows.dropna(subset=["class"])
                .groupby([sp_col, "class"], sort=False)
                .size()
                .reset_index(name="_n")
                .sort_values("_n", ascending=False)
                .drop_duplicates(subset=[sp_col])
            )
            top_cls_map = dict(zip(cc[sp_col], cc["class"].astype(str)))
        if has_kmeans and top_50_rows["_km_cluster"].notna().any():
            kc = (
                top_50_rows.dropna(subset=["_km_cluster"])
                .groupby([sp_col, "_km_cluster"], sort=False)
                .size()
                .reset_index(name="_n")
                .sort_values("_n", ascending=False)
                .drop_duplicates(subset=[sp_col])
            )
            top_km_map = dict(zip(kc[sp_col], kc["_km_cluster"].astype(str)))

        for _, r in sp_tbl.iterrows():
            sp_key = r[sp_col]
            recs = int(r["records"])
            is_dec = bool(r["_decline_flag"])
            avg_i = (
                round(float(r["avg_issues"]), 2)
                if has_issues and pd.notna(r.get("avg_issues"))
                else None
            )
            if is_dec:
                status = "Possible decline signal — review first"
                rec_action = "Conduct standardized repeat surveys with fixed effort and verify habitat pressures."
            elif recs == 1:
                status = "Single sighting — verify rarity"
                rec_action = "Run targeted habitat search to distinguish true rarity from under-sampling."
            elif recs == 2:
                status = "Low records (2) — verify coverage"
                rec_action = "Schedule repeat seasonal observations at logged locations."
            else:
                status = "Monitor & log survey effort"
                rec_action = "Maintain consistent monitoring records with date, coordinates, and search time."

            priority_species.append(
                {
                    "species": str(sp_key),
                    "region": top_reg_map.get(sp_key, selected_region_label),
                    "cluster_zone": top_km_map.get(sp_key, "—"),
                    "taxon_group": top_grp_map.get(sp_key, "—"),
                    "taxon_class": top_cls_map.get(sp_key, "—"),
                    "records": recs,
                    "avg_issues": avg_i,
                    "screening_status": status,
                    "recommended_action": rec_action,
                }
            )

    # K-means cluster zone summary (for stacked bar & scorecard)
    cluster_summary: list[dict[str, Any]] = []
    if has_kmeans:
        for prof in km.get("cluster_profiles", []):
            cluster_summary.append(
                {
                    "cluster_name": prof["cluster_name"],
                    "records": prof["count"],
                    "share_pct": prof["share_pct"],
                    "borderline_count": prof["borderline_count"],
                    "mean_centroid_distance": prof["mean_centroid_distance"],
                }
            )

    region_cluster_matrix: list[dict[str, Any]] = []
    if has_kmeans and work["_km_cluster"].notna().any():
        top_regs = [r["region"] for r in region_rows[:12]]
        sub_rc = work[
            work[chosen_region_col].astype(str).isin(top_regs)
            & work["_km_cluster"].notna()
        ]
        if not sub_rc.empty:
            rc_counts = (
                sub_rc.groupby([chosen_region_col, "_km_cluster"])
                .size()
                .reset_index(name="records")
            )
            region_cluster_matrix = [
                {
                    "region": str(r[chosen_region_col]),
                    "cluster_name": str(r["_km_cluster"]),
                    "records": int(r["records"]),
                }
                for _, r in rc_counts.iterrows()
            ]

    region_group_matrix: list[dict[str, Any]] = []
    if group_col:
        top_groups = (
            work[group_col].dropna().astype(str).value_counts().head(6).index.tolist()
        )
        top_regs = [r["region"] for r in region_rows[:12]]
        sub_rg = work[
            work[chosen_region_col].astype(str).isin(top_regs)
            & work[group_col].astype(str).isin(top_groups)
        ]
        if not sub_rg.empty:
            rg_counts = (
                sub_rg.groupby([chosen_region_col, group_col])
                .size()
                .reset_index(name="records")
            )
            region_group_matrix = [
                {
                    "region": str(r[chosen_region_col]),
                    "taxon_group": str(r[group_col]),
                    "records": int(r["records"]),
                }
                for _, r in rg_counts.iterrows()
            ]

    # Geo map sample points
    map_points: list[dict[str, Any]] = []
    if has_lat_lon:
        geo_df = detail_df.dropna(subset=[mapping.lat_col, mapping.lon_col]).copy()
        geo_df["_lat"] = pd.to_numeric(geo_df[mapping.lat_col], errors="coerce")
        geo_df["_lon"] = pd.to_numeric(geo_df[mapping.lon_col], errors="coerce")
        geo_df = geo_df.dropna(subset=["_lat", "_lon"])
        geo_df = geo_df[geo_df["_lat"].between(-90, 90) & geo_df["_lon"].between(-180, 180)]
        cap = max(100, min(int(max_map_points), 5000))
        if len(geo_df) > cap:
            geo_df = geo_df.sample(n=cap, random_state=random_state)
        tier_lookup = {r["region"]: r["priority_tier"] for r in region_rows}
        out_geo = pd.DataFrame(
            {
                "lat": geo_df["_lat"].round(4).to_numpy(),
                "lon": geo_df["_lon"].round(4).to_numpy(),
                "region": geo_df[chosen_region_col].astype(str).to_numpy(),
            }
        )
        out_geo["priority_tier"] = out_geo["region"].map(tier_lookup).fillna("Monitor")
        out_geo["cluster_name"] = (
            geo_df["_km_cluster"]
            .astype("object")
            .where(geo_df["_km_cluster"].notna(), "Unclustered")
            .astype(str)
            .to_numpy()
        )
        out_geo["species"] = (
            geo_df[sp_col]
            .astype("object")
            .where(geo_df[sp_col].notna(), None)
            .to_numpy()
            if sp_col
            else None
        )
        out_geo["taxon_group"] = (
            geo_df[group_col]
            .astype("object")
            .where(geo_df[group_col].notna(), None)
            .to_numpy()
            if group_col
            else None
        )
        out_geo["n_issues"] = geo_df["n_issues"].to_numpy() if has_issues else None
        map_points = out_geo.to_dict(orient="records")

    domains = _detect_present_domains(detail_df, mapping)
    highest_reg = region_rows[0] if region_rows else None
    exec_recommendations: list[dict[str, str]] = []
    if highest_reg:
        exec_recommendations.append(
            {
                "priority": "P1 — Survey & Verification",
                "target": highest_reg["region"],
                "action": (
                    f"Prioritize data-quality review and standardized repeat visits in {highest_reg['region']} "
                    f"(exploratory priority index {highest_reg['priority_index']}/100; "
                    f"{highest_reg['low_record_species']:,} low-record species"
                    + (
                        f", {highest_reg['borderline_records']} borderline K-means record(s)"
                        if highest_reg["borderline_records"] is not None
                        else ""
                    )
                    + (
                        f", avg {highest_reg['avg_issues']} issue flags"
                        if highest_reg["avg_issues"] is not None
                        else ""
                    )
                    + ")."
                ),
            }
        )
    if has_kmeans:
        exec_recommendations.append(
            {
                "priority": "P1 — Cluster-Stratified Sampling",
                "target": f"{km['n_clusters']} K-means groups",
                "action": (
                    f"Use the {km['n_clusters']} K-means profile(s) (silhouette={km.get('silhouette_score')}) "
                    "to balance field visits across every habitat/monitoring group and review the "
                    f"{km['borderline_count']:,} borderline record(s) farthest from their center."
                ),
            }
        )
    if not can_check_decline:
        exec_recommendations.append(
            {
                "priority": "P1 — Establish Baseline",
                "target": "All monitored regions",
                "action": (
                    "Collect multi-year repeated observations with recorded survey effort (observer hours / transects) "
                    f"to move beyond this single-period window ({date_span_text})."
                ),
            }
        )
    if domains["has_plants"]:
        exec_recommendations.append(
            {
                "priority": "P2 — Habitat & Flora",
                "target": "Vegetated / native plant areas",
                "action": "Protect intact native flora, track invasive-species pressure, and align plant surveys with flowering/growing seasons.",
            }
        )
    if domains["has_animals"]:
        exec_recommendations.append(
            {
                "priority": "P2 — Wildlife Corridors",
                "target": "Observed fauna habitats",
                "action": "Maintain habitat connectivity, reduce disturbance during breeding seasons, and validate low-record sightings with local specialists.",
            }
        )
    if domains["has_water_bodies"] and any(
        c in detail_df.columns and detail_df[c].notna().any()
        for c in mapping.water_indicator_cols
    ):
        exec_recommendations.append(
            {
                "priority": "P2 — Water & Wetland Indicators",
                "target": "Populated water-monitoring sites",
                "action": "Maintain riparian vegetation buffers, limit runoff, and benchmark pH/DO/turbidity indicators against regional official water standards.",
            }
        )

    index_formula = (
        "Exploratory proxy (0-100): weighted mix of low-record species % "
        + ("(35%)" if can_check_decline else "(45%)")
        + (", possible-decline species % (35%)" if can_check_decline else "")
        + (", K-means borderline-record % (20%)" if has_kmeans else "")
        + (", normalized avg issues (20%)" if has_issues else "")
        + (", missing-coordinate % (15%)" if has_lat_lon else "")
        + " (weights re-normalized over available signals). NOT IUCN Red List status."
    )

    total_records = int(len(work))
    total_species = int(work[sp_col].nunique(dropna=True)) if sp_col else 0
    low_rec_global = (
        int((work[sp_col].dropna().astype(str).value_counts() <= 2).sum())
        if sp_col
        else 0
    )
    avg_issues_global = round(float(work["n_issues"].mean()), 2) if has_issues else None

    return make_json_safe(
        {
            "supported": True,
            "is_synthetic_demo": is_demo,
            "region_col": chosen_region_col,
            "available_region_cols": available_region_cols,
            "available_regions": available_regions,
            "selected_region_filter": selected_region_label,
            "group_col": group_col,
            "available_groups": available_groups,
            "selected_group_filter": kingdom_filter or "All",
            "has_kmeans": has_kmeans,
            "kmeans_meta": (
                {
                    "algorithm": km["algorithm"],
                    "n_clusters": km["n_clusters"],
                    "auto_k_used": km["auto_k_used"],
                    "silhouette_score": km.get("silhouette_score"),
                    "borderline_count": km["borderline_count"],
                    "borderline_pct": km["borderline_pct"],
                    "unit": km["unit"],
                }
                if has_kmeans
                else None
            ),
            "available_clusters": available_clusters,
            "selected_cluster_filter": cluster_filter or "All",
            "forest_filter": {
                "available": forest_col is not None,
                "column": forest_col,
                "forest_row_count": forest_row_count,
                "applied": forest_filter_applied,
                "notice": forest_notice,
            },
            "date_span": date_span_text,
            "can_check_decline": can_check_decline,
            "kpis": {
                "regions_count": len(region_rows),
                "total_records": total_records,
                "species_richness": total_species,
                "low_record_species": low_rec_global,
                "low_record_pct": (
                    round((low_rec_global / total_species) * 100, 1)
                    if total_species
                    else 0.0
                ),
                "avg_issues": avg_issues_global,
                "k_clusters": km["n_clusters"] if has_kmeans else None,
                "borderline_count": km["borderline_count"] if has_kmeans else None,
                "borderline_pct": km["borderline_pct"] if has_kmeans else None,
            },
            "index_methodology": index_formula,
            "region_summary": region_rows,
            "cluster_summary": cluster_summary,
            "region_cluster_matrix": region_cluster_matrix,
            "priority_species": priority_species,
            "region_group_matrix": region_group_matrix,
            "has_map": bool(map_points),
            "map_points_total_available": int(len(detail_df)) if has_lat_lon else 0,
            "map_points": map_points,
            "recommendations": exec_recommendations,
            "disclaimer": (
                "Monitoring Priority Index is an exploratory screening score combining sampling sparsity, "
                "K-means centroid-distance borderline rates, data-quality flags, and (when multi-period dates exist) "
                "statistical trend signals. It is NOT an official IUCN Red List assessment and does NOT replace "
                "expert ecological field evaluation."
            ),
        }
    )
