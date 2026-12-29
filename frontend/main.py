"""Streamlit frontend for the K-means species monitoring & conservation-support app.

All dataset loading, validation, preprocessing, K-means clustering (the sole
unsupervised ML algorithm), non-ML trend screening, and brief synthesis run in the
FastAPI backend (api.py). This UI calls the API over HTTP only.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

DEFAULT_API_URL: str = os.getenv("SPECIES_API_URL", "http://127.0.0.1:8000")
DEFAULT_RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Page setup & subtle visual polish
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Species Monitoring — K-means Workbench",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .demo-banner {
        background-color: #FEF3C7;
        border-left: 5px solid #D97706;
        padding: 0.75rem 1rem;
        border-radius: 4px;
        color: #78350F;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    .limit-note {
        background-color: #F1F5F9;
        border-left: 4px solid #475569;
        padding: 0.6rem 0.9rem;
        border-radius: 4px;
        color: #1E293B;
        font-size: 0.87rem;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API client helpers
# ---------------------------------------------------------------------------


def _api_base() -> str:
    return st.session_state.get("api_url", DEFAULT_API_URL).rstrip("/")


def api_get(
    path: str, params: dict[str, Any] | None = None, timeout: int = 120
) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{_api_base()}{path}", params=params, timeout=timeout)
        if resp.status_code >= 400:
            st.error(f"API error ({resp.status_code}): {_extract_error(resp)}")
            return None
        return resp.json()
    except requests.ConnectionError:
        st.error(
            f"Cannot reach FastAPI backend at `{_api_base()}`. "
            r"Start it with: `uvicorn backend.api:app --host 127.0.0.1 --port 8000`"
        )
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def api_post(
    path: str,
    json_body: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    timeout: int = 180,
) -> dict[str, Any] | None:
    try:
        resp = requests.post(
            f"{_api_base()}{path}",
            json=json_body,
            files=files,
            timeout=timeout,
        )
        if resp.status_code >= 400:
            st.error(f"API error ({resp.status_code}): {_extract_error(resp)}")
            return None
        return resp.json()
    except requests.ConnectionError:
        st.error(
            f"Cannot reach FastAPI backend at `{_api_base()}`. "
            r"Start it with: `uvicorn backend.api:app --host 127.0.0.1 --port 8000`"
        )
        return None
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def _extract_error(resp: requests.Response) -> str:
    try:
        payload = resp.json()
        return str(payload.get("detail", payload))
    except Exception:
        return resp.text or "Unknown error"


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _show_limit_note(text: str) -> None:
    st.markdown(
        f"<div class='limit-note'><strong>Limitation &amp; interpretation:</strong> {text}</div>",
        unsafe_allow_html=True,
    )


def _show_demo_banner_if_needed(summary: dict[str, Any]) -> None:
    meta = summary.get("metadata", {})
    if meta.get("is_synthetic_demo"):
        st.markdown(
            "<div class='demo-banner'><strong>SYNTHETIC DEMO DATA ACTIVE:</strong> "
            f"<code>{meta.get('filename')}</code> contains synthetic demonstration records only. "
            "Do NOT interpret any clusters, borderline records, or trend signals "
            "as real biodiversity observations or conservation findings. Upload a real CSV or "
            "download the documented Kaggle dataset in the sidebar.</div>",
            unsafe_allow_html=True,
        )


def _clear_ui_analysis_state() -> None:
    for key in (
        "last_kmeans",
        "last_trends",
        "last_brief",
        "last_simple",
        "last_regional",
    ):
        st.session_state.pop(key, None)


def _refresh_summary() -> dict[str, Any] | None:
    summary = api_get("/dataset/summary")
    if summary is not None:
        st.session_state["dataset_summary"] = summary
    return summary


# ---------------------------------------------------------------------------
# Sidebar: backend status, dataset source, navigation
# ---------------------------------------------------------------------------


def render_sidebar() -> tuple[str, dict[str, Any] | None]:
    with st.sidebar:
        st.title("Species Monitoring")
        st.caption("Focused **K-means Clustering** biodiversity workbench")

        api_url = st.text_input(
            "FastAPI Backend URL",
            value=st.session_state.get(
                "api_url", os.getenv("SPECIES_API_URL", DEFAULT_API_URL)
            ),
        )
        st.session_state["api_url"] = api_url

        health = None
        try:
            r = requests.get(f"{api_url.rstrip('/')}/health", timeout=5)
            if r.status_code == 200:
                health = r.json()
        except Exception:
            health = None

        if health:
            cache = health.get("cache", {})
            st.success(
                f"Backend connected · {cache.get('cached_entries', 0)} cached run(s)"
            )
        else:
            st.error("Backend offline")
            st.code(
                "uvicorn backend.api:app --host 127.0.0.1 --port 8000",
                language="powershell",
            )
            return "Overview & Mapping", None

        st.divider()
        st.subheader("Data Source")

        datasets_resp = api_get("/datasets")
        if datasets_resp:
            local_items = datasets_resp.get("datasets", [])
            active_id = datasets_resp.get("active_dataset_id")
            if local_items:
                labels = {
                    item["id"]: (
                        f"[SYNTHETIC DEMO] {item['id']} ({item['size_kb']} KB)"
                        if item["is_synthetic_demo"]
                        else f"{item['id']} ({item['size_kb']} KB)"
                    )
                    for item in local_items
                }
                ids = [item["id"] for item in local_items]
                default_idx = ids.index(active_id) if active_id in ids else 0
                selected_id = st.selectbox(
                    "Local / Demo CSV",
                    options=ids,
                    index=default_idx,
                    format_func=lambda x: labels[x],
                )
                if st.button("Load selected CSV", width="stretch"):
                    res = api_post(
                        "/datasets/select", json_body={"dataset_id": selected_id}
                    )
                    if res:
                        st.session_state["dataset_summary"] = res
                        _clear_ui_analysis_state()
                        st.rerun()
            else:
                st.info("No CSV files found in `data/` or workspace.")

            uploaded = st.file_uploader("Upload a local CSV", type=["csv"])
            if uploaded is not None and st.button(
                "Upload & activate CSV", width="stretch"
            ):
                res = api_post(
                    "/datasets/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                )
                if res:
                    st.session_state["dataset_summary"] = res
                    _clear_ui_analysis_state()
                    st.success(f"Uploaded and loaded `{uploaded.name}`.")
                    st.rerun()

            kaggle_info = datasets_resp.get("kaggle_status", {})
            rec = kaggle_info.get("recommended_dataset", {})
            with st.expander("Kaggle Dataset Retrieval"):
                st.markdown(
                    f"**Recommended:** [{rec.get('title')}]({rec.get('url')})  \n"
                    f"**Owner:** {rec.get('owner')}  \n"
                    f"**License:** [{rec.get('license_name')}]({rec.get('license_url')})  \n"
                    f"**Expected file:** `{rec.get('expected_file')}`"
                )
                st.caption(kaggle_info.get("setup_note", ""))
                ready = kaggle_info.get("ready_for_download", False)
                st.write(
                    f"`kagglehub`: **{'Yes' if kaggle_info.get('kagglehub_installed') else 'No'}** | "
                    f"CLI: **{'Yes' if kaggle_info.get('cli_installed') else 'No'}** | "
                    f"Credentials: **{'Yes' if (kaggle_info.get('credentials_file_exists') or kaggle_info.get('credentials_env_configured')) else 'No'}**"
                )
                slug_input = st.text_input("Kaggle slug", value=rec.get("slug", ""))
                if st.button(
                    "Download from Kaggle into data/",
                    disabled=not ready,
                    width="stretch",
                ):
                    with st.spinner("Downloading from Kaggle..."):
                        dl = api_post(
                            "/datasets/kaggle-download",
                            json_body={
                                "slug": slug_input,
                                "auto_load_first_csv": True,
                            },
                            timeout=300,
                        )
                    if dl:
                        st.success(dl["download"]["message"])
                        if dl.get("loaded_summary"):
                            st.session_state["dataset_summary"] = dl["loaded_summary"]
                            _clear_ui_analysis_state()
                        st.rerun()

        st.divider()
        page = st.radio(
            "Workspace",
            options=[
                "Regional Dashboard",
                "Simple Summary",
                "Overview & Mapping",
                "K-means Clustering",
                "Possible Decline Screening",
                "Conservation Support Brief",
            ],
        )

        st.divider()
        st.caption(
            "Sole ML algorithm: **K-means Clustering** (auto-k, feature separation & "
            "centroid-distance review). Cannot prove population decline or replace "
            "expert ecological assessment."
        )

    summary = st.session_state.get("dataset_summary")
    if summary is None:
        summary = _refresh_summary()
    return page, summary


# ---------------------------------------------------------------------------
# Page 1: Regional Dashboard (landing page, integrated with K-means)
# ---------------------------------------------------------------------------


def page_regional_dashboard(summary: dict[str, Any]) -> None:
    st.title("Regional Biodiversity Monitoring Dashboard")
    st.caption(
        "Integrated with **K-means clustering** (auto-k habitat/monitoring groups & "
        "centroid-distance borderline records). Exploratory screening — NOT IUCN Red List status."
    )
    _show_demo_banner_if_needed(summary)

    # Load baseline regional data (backend auto-runs default K-means once and caches it)
    data = st.session_state.get("last_regional")
    if data is None:
        with st.spinner("Running default K-means & loading regional dashboard..."):
            data = api_get("/analysis/regional-dashboard")
            if data:
                st.session_state["last_regional"] = data

    if not data or not data.get("supported"):
        st.warning(
            (data or {}).get("reason", "Could not load regional dashboard data.")
        )
        return

    # Filter toolbar
    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([1.6, 1.6, 1.5, 1.9, 1.3])
        reg_col_opts = data.get("available_region_cols", [])
        cur_reg_col = data.get("region_col", reg_col_opts[0] if reg_col_opts else "")
        with f1:
            sel_reg_col = st.selectbox(
                "Group by geography",
                options=reg_col_opts,
                index=(
                    reg_col_opts.index(cur_reg_col)
                    if cur_reg_col in reg_col_opts
                    else 0
                ),
                key="reg_group_col",
            )
        reg_opts = ["All"] + data.get("available_regions", [])
        cur_reg_f = data.get("selected_region_filter", "All regions")
        cur_reg_f_val = "All" if cur_reg_f == "All regions" else cur_reg_f
        with f2:
            sel_region = st.selectbox(
                "Drill into region",
                options=reg_opts,
                index=reg_opts.index(cur_reg_f_val) if cur_reg_f_val in reg_opts else 0,
                key="reg_drill",
            )
        grp_opts = ["All"] + data.get("available_groups", [])
        cur_grp = data.get("selected_group_filter", "All")
        with f3:
            sel_group = st.selectbox(
                "Taxonomic group",
                options=grp_opts,
                index=grp_opts.index(cur_grp) if cur_grp in grp_opts else 0,
                key="reg_taxon_grp",
            )
        km_opts = ["All"] + data.get("available_clusters", [])
        cur_km = data.get("selected_cluster_filter", "All")
        with f4:
            sel_cluster = st.selectbox(
                "K-means cluster zone",
                options=km_opts,
                index=km_opts.index(cur_km) if cur_km in km_opts else 0,
                disabled=not data.get("has_kmeans", False),
                key="reg_cluster_filter",
            )
        ff_info = data.get("forest_filter", {})
        with f5:
            st.write("")
            forest_only = st.toggle(
                "Forest only",
                value=bool(ff_info.get("applied", False)),
                disabled=not ff_info.get("available", False),
                help=ff_info.get("notice", ""),
                key="reg_forest_only",
            )

    need_refresh = (
        sel_reg_col != data.get("region_col")
        or (sel_region != "All" and sel_region != data.get("selected_region_filter"))
        or (sel_region == "All" and data.get("selected_region_filter") != "All regions")
        or sel_group != data.get("selected_group_filter")
        or sel_cluster != data.get("selected_cluster_filter")
        or bool(forest_only) != bool(ff_info.get("applied", False))
    )
    if need_refresh:
        params: dict[str, Any] = {
            "region_col": sel_reg_col,
            "forest_only": bool(forest_only),
        }
        if sel_region != "All":
            params["region_filter"] = sel_region
        if sel_group != "All":
            params["kingdom_filter"] = sel_group
        if sel_cluster != "All":
            params["cluster_filter"] = sel_cluster
        with st.spinner("Updating regional view..."):
            refreshed = api_get("/analysis/regional-dashboard", params=params)
            if refreshed:
                st.session_state["last_regional"] = refreshed
                data = refreshed

    if not data.get("supported"):
        st.warning(data.get("reason", "No records match the selected filters."))
        return

    ff = data["forest_filter"]
    if not ff["available"]:
        st.info(ff["notice"])
    elif ff["applied"]:
        st.success(
            f"Filtered to {data['kpis']['total_records']:,} record(s) where `{ff['column']}` matches `forest`."
        )

    # KPI Row
    kpis = data["kpis"]
    km_meta = data.get("kmeans_meta") or {}
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Regions", f"{kpis['regions_count']:,}")
    m2.metric("Records", f"{kpis['total_records']:,}")
    m3.metric("Species", f"{kpis['species_richness']:,}")
    m4.metric(
        "Low-record (≤2)",
        f"{kpis['low_record_species']:,}",
        delta=f"{kpis['low_record_pct']}%",
        delta_color="off",
    )
    m5.metric(
        "K-means Groups",
        "N/A" if kpis["k_clusters"] is None else f"k={kpis['k_clusters']}",
        delta=(
            f"sil={km_meta.get('silhouette_score')}"
            if km_meta.get("silhouette_score") is not None
            else None
        ),
        delta_color="off",
    )
    m6.metric(
        "Borderline Rows",
        "N/A" if kpis["borderline_count"] is None else f"{kpis['borderline_count']:,}",
        delta=(
            f"{kpis['borderline_pct']}%"
            if kpis.get("borderline_pct") is not None
            else None
        ),
        delta_color="off",
    )

    st.caption(
        f"**Observation span:** {data['date_span']}  |  "
        f"**Decline screening:** {'Available (statistical)' if data['can_check_decline'] else 'Disabled (single snapshot)'}  |  "
        f"**Active scope:** {data['selected_region_filter']} · {data['selected_group_filter']} · {data['selected_cluster_filter']}"
        + (" · cached" if data.get("from_cache") else "")
    )

    reg_df = pd.DataFrame(data["region_summary"])
    tier_colors = {
        "High review priority": "#DC2626",
        "Moderate review priority": "#D97706",
        "Lower review priority": "#0F766E",
    }

    # Row 1: Geo Map + Regional Priority Bar
    left, right = st.columns([1.25, 1])
    with left:
        with st.container(border=True):
            map_hdr_l, map_hdr_r = st.columns([1.4, 1])
            with map_hdr_l:
                st.subheader("Geographic Observation Map")
            with map_hdr_r:
                color_mode = st.radio(
                    "Color map by",
                    options=["K-means cluster", "Priority tier"],
                    horizontal=True,
                    disabled=not data.get("has_kmeans", False),
                    label_visibility="collapsed",
                )
            if data.get("has_map"):
                map_df = pd.DataFrame(data["map_points"])
                if color_mode == "K-means cluster" and data.get("has_kmeans"):
                    fig_map = px.scatter_geo(
                        map_df,
                        lat="lat",
                        lon="lon",
                        color="cluster_name",
                        hover_name="species",
                        hover_data={
                            "region": True,
                            "priority_tier": True,
                            "taxon_group": True,
                            "lat": True,
                            "lon": True,
                        },
                        projection="natural earth",
                        color_discrete_sequence=px.colors.qualitative.Safe,
                        labels={"cluster_name": "K-means group"},
                    )
                else:
                    fig_map = px.scatter_geo(
                        map_df,
                        lat="lat",
                        lon="lon",
                        color="priority_tier",
                        color_discrete_map=tier_colors,
                        hover_name="species",
                        hover_data={
                            "region": True,
                            "cluster_name": True,
                            "taxon_group": True,
                            "lat": True,
                            "lon": True,
                        },
                        projection="natural earth",
                        category_orders={
                            "priority_tier": [
                                "High review priority",
                                "Moderate review priority",
                                "Lower review priority",
                            ]
                        },
                        labels={"priority_tier": "Review tier"},
                    )
                fig_map.update_traces(marker=dict(size=6, opacity=0.78))
                fig_map.update_geos(
                    showcountries=True,
                    countrycolor="#CBD5E1",
                    showland=True,
                    landcolor="#F1F5F9",
                    showocean=True,
                    oceancolor="#E0F2FE",
                    showframe=False,
                )
                fig_map.update_layout(
                    height=380,
                    margin=dict(l=0, r=0, t=8, b=8),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.16,
                        xanchor="center",
                        x=0.5,
                    ),
                )
                st.plotly_chart(fig_map, width="stretch")
            else:
                st.info("Map unavailable: no valid latitude/longitude columns mapped.")

    with right:
        with st.container(border=True):
            st.subheader("Priority Index by Region")
            st.caption("Exploratory 0–100 screening score (not IUCN status)")
            top_reg_chart = reg_df.head(12).sort_values("priority_index", ascending=True)
            fig_bar = px.bar(
                top_reg_chart,
                x="priority_index",
                y="region",
                color="priority_tier",
                orientation="h",
                text="priority_index",
                color_discrete_map=tier_colors,
                hover_data=[
                    "records",
                    "species_richness",
                    "low_record_species",
                    "dominant_cluster",
                    "borderline_records",
                ],
                labels={
                    "priority_index": "Priority index (0–100)",
                    "region": data["region_col"],
                    "priority_tier": "Review tier",
                },
            )
            fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            fig_bar.update_layout(
                height=380,
                xaxis=dict(range=[0, 110]),
                margin=dict(l=0, r=20, t=8, b=8),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.16,
                    xanchor="center",
                    x=0.5,
                ),
            )
            st.plotly_chart(fig_bar, width="stretch")

    # Row 2: K-means Cluster Mix by Region + Regional Scorecard
    r2_l, r2_r = st.columns([1, 1.35])
    with r2_l:
        with st.container(border=True):
            st.subheader("K-means Cluster Mix by Region")
            rc_list = data.get("region_cluster_matrix", [])
            if rc_list:
                rc_df = pd.DataFrame(rc_list)
                fig_rc = px.bar(
                    rc_df,
                    x="records",
                    y="region",
                    color="cluster_name",
                    orientation="h",
                    barmode="stack",
                    labels={
                        "records": "Records",
                        "region": data["region_col"],
                        "cluster_name": "K-means group",
                    },
                    color_discrete_sequence=px.colors.qualitative.Safe,
                )
                fig_rc.update_layout(
                    height=330,
                    margin=dict(l=0, r=10, t=8, b=8),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.28,
                        xanchor="center",
                        x=0.5,
                    ),
                )
                st.plotly_chart(fig_rc, width="stretch")
            else:
                st.info("Cluster breakdown will appear after K-means runs.")

    with r2_r:
        with st.container(border=True):
            st.subheader("Regional Comparison Scorecard")
            cols_show = [
                c
                for c in [
                    "region",
                    "priority_index",
                    "priority_tier",
                    "dominant_cluster",
                    "records",
                    "species_richness",
                    "low_record_species",
                    "borderline_records",
                    "avg_issues",
                    "decline_signal_species",
                ]
                if c in reg_df.columns and reg_df[c].notna().any()
            ]
            st.dataframe(
                reg_df[cols_show],
                hide_index=True,
                height=330,
                width="stretch",
                column_config={
                    "priority_index": st.column_config.ProgressColumn(
                        "Priority index",
                        min_value=0,
                        max_value=100,
                        format="%.1f",
                    ),
                },
            )

    # Row 3: K-means Cluster Summary & Taxonomic Mix
    r3_l, r3_r = st.columns([1.2, 1])
    with r3_l:
        with st.container(border=True):
            st.subheader("K-means Cluster Zones Overview")
            cs = data.get("cluster_summary", [])
            if cs:
                st.dataframe(
                    pd.DataFrame(cs), hide_index=True, width="stretch"
                )
            else:
                st.info("No K-means summary available.")
    with r3_r:
        with st.container(border=True):
            st.subheader("Taxonomic Coverage by Region")
            rg_list = data.get("region_group_matrix", [])
            if rg_list:
                rg_df = pd.DataFrame(rg_list)
                fig_rg = px.bar(
                    rg_df,
                    x="records",
                    y="region",
                    color="taxon_group",
                    orientation="h",
                    barmode="stack",
                    labels={
                        "records": "Records",
                        "region": data["region_col"],
                        "taxon_group": data.get("group_col") or "Group",
                    },
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_rg.update_layout(
                    height=260,
                    margin=dict(l=0, r=10, t=8, b=8),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.30,
                        xanchor="center",
                        x=0.5,
                    ),
                )
                st.plotly_chart(fig_rg, width="stretch")
            else:
                st.info("No taxonomic group column mapped.")

    # Row 4: Priority species table + export
    with st.container(border=True):
        sp_hdr_l, sp_hdr_r = st.columns([4, 1])
        with sp_hdr_l:
            st.subheader(
                f"Priority Species for Review — {data['selected_region_filter']}"
            )
        sp_rows = data.get("priority_species", [])
        if sp_rows:
            sp_df = pd.DataFrame(sp_rows)
            with sp_hdr_r:
                st.download_button(
                    "Export CSV",
                    data=_df_to_csv_bytes(sp_df),
                    file_name="regional_priority_species.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.dataframe(
                sp_df, hide_index=True, height=320, width="stretch"
            )
        else:
            st.info("No species column mapped for species-level prioritization.")

    # Row 5: Executive recommendations + Markdown download
    with st.container(border=True):
        rec_hdr_l, rec_hdr_r = st.columns([4, 1.3])
        with rec_hdr_l:
            st.subheader("Executive Monitoring Recommendations")
        recs = data.get("recommendations", [])
        md_lines = ["# Regional Biodiversity Monitoring Executive Report (K-means)", ""]
        if data.get("is_synthetic_demo"):
            md_lines.extend(
                ["> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**", ""]
            )
        md_lines.extend(
            [
                f"- **Scope:** {data['selected_region_filter']} | Group: {data['selected_group_filter']} | Cluster: {data['selected_cluster_filter']} | Forest only: {'On' if ff['applied'] else 'Off'}",
                f"- **Date span:** {data['date_span']} | Decline screening: {'Available' if data['can_check_decline'] else 'Unavailable (single snapshot)'}",
                f"- **Records:** {kpis['total_records']:,} | **Species:** {kpis['species_richness']:,} | **K-means k:** {kpis['k_clusters']} | **Borderline rows:** {kpis['borderline_count']}",
                "",
                "## Recommendations",
            ]
        )
        for rc in recs:
            md_lines.append(
                f"- **{rc['priority']} ({rc['target']}):** {rc['action']}"
            )
        md_lines.extend(
            [
                "",
                "## Methodology & Limitations",
                f"- {data['index_methodology']}",
                f"- {data['disclaimer']}",
            ]
        )
        with rec_hdr_r:
            st.download_button(
                "Download Report (MD)",
                data="\n".join(md_lines).encode("utf-8"),
                file_name="regional_monitoring_kmeans_report.md",
                mime="text/markdown",
                width="stretch",
            )
        if recs:
            st.dataframe(pd.DataFrame(recs), hide_index=True, width="stretch")

    _show_limit_note(f"{data['index_methodology']} {data['disclaimer']}")


# ---------------------------------------------------------------------------
# Page 2: Simple Plain-English Summary
# ---------------------------------------------------------------------------


def page_simple_summary(summary: dict[str, Any]) -> None:
    st.header("Simple Conservation Summary")
    _show_demo_banner_if_needed(summary)

    if st.button("Refresh Summary", type="primary"):
        st.session_state.pop("last_simple", None)

    res = st.session_state.get("last_simple")
    if res is None:
        with st.spinner("Preparing plain-English summary from K-means results..."):
            res = api_get("/analysis/simple-summary")
            if res:
                st.session_state["last_simple"] = res

    if not res:
        st.info("Could not load summary. Ensure the FastAPI backend is running.")
        return

    st.info(res["headline"])

    qs = res["quick_stats"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", f"{qs['total_records']:,}")
    m2.metric(
        "Species Found",
        "N/A" if qs["species_count"] is None else f"{qs['species_count']:,}",
    )
    m3.metric(
        "Locations",
        "N/A" if qs["location_count"] is None else f"{qs['location_count']:,}",
    )
    m4.metric(
        "K-means Groups",
        "N/A" if qs.get("k_clusters") is None else f"{qs['k_clusters']}",
    )
    m5.metric(
        "Borderline Rows",
        "N/A" if qs.get("borderline_count") is None else f"{qs['borderline_count']:,}",
    )
    st.caption(
        f"**Date range:** {qs['date_span']}  |  **Decline check:** {qs['decline_check_message']}"
    )

    if res.get("cluster_overview"):
        st.divider()
        st.subheader("1. Habitat / Monitoring Groups Found by K-means")
        st.dataframe(
            pd.DataFrame(res["cluster_overview"]),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("2. Species That May Need Closer Checking")
    sp_list = res.get("species_needing_attention", [])
    if sp_list:
        sp_df = pd.DataFrame(sp_list).rename(
            columns={
                "species": "Species",
                "status_label": "Why Check",
                "observed_evidence": "What the Data Shows",
                "suggested_action": "What to Do Next",
            }
        )
        st.dataframe(sp_df, width="stretch", hide_index=True)
    else:
        st.write("No species met priority flags yet.")

    st.divider()
    st.subheader("3. Places to Check First")
    loc_list = res.get("locations_to_check", [])
    if loc_list:
        loc_df = pd.DataFrame(loc_list).rename(
            columns={
                "location": "Location",
                "status_label": "Why Check",
                "observed_evidence": "What the Data Shows",
            }
        )
        st.dataframe(loc_df, width="stretch", hide_index=True)
    else:
        st.write("No specific locations flagged yet.")

    st.divider()
    st.subheader("4. Simple Steps to Support Habitats & Monitoring")
    for act in res.get("environment_actions", []):
        st.markdown(
            f"**{act['area']}**\n- **Action:** {act['action']}\n- *Why:* {act['why']}"
        )

    st.divider()
    st.subheader("5. Please Keep in Mind")
    for lim in res.get("limitations_simple", []):
        st.warning(lim)

    md_lines = ["# Simple Species Monitoring Summary (K-means)", "", res["headline"], ""]
    if res.get("is_synthetic_demo"):
        md_lines.insert(
            1, "> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**\n"
        )
    if res.get("cluster_overview"):
        md_lines.extend(["## K-means Groups"])
        for g in res["cluster_overview"]:
            md_lines.append(
                f"- **{g['group']}**: {g['records']} records ({g['share_pct']}%), {g['borderline_records']} borderline"
            )
    md_lines.extend(["", "## Species to Check"])
    for s in sp_list:
        md_lines.append(
            f"- **{s['species']}** ({s['status_label']}): {s['observed_evidence']}"
        )
    md_lines.extend(["", "## Places to Check"])
    for l in loc_list:
        md_lines.append(
            f"- **{l['location']}** ({l['status_label']}): {l['observed_evidence']}"
        )
    st.download_button(
        "Download Simple Summary (Markdown)",
        data="\n".join(md_lines).encode("utf-8"),
        file_name="simple_conservation_summary.md",
        mime="text/markdown",
    )


# ---------------------------------------------------------------------------
# Page 3: Overview & Column Mapping
# ---------------------------------------------------------------------------


def page_overview(summary: dict[str, Any]) -> None:
    st.header("Dataset Overview & Column Mapping")
    _show_demo_banner_if_needed(summary)

    meta = summary["metadata"]
    readiness = summary["analysis_readiness"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{meta['row_count']:,}")
    c2.metric("Columns", f"{meta['column_count']}")
    c3.metric("Exact Duplicates", f"{summary['exact_duplicate_rows']:,}")
    key_dupes = summary.get("species_date_location_duplicates")
    c4.metric(
        "Species-Date-Location Dupes",
        "N/A" if key_dupes is None else f"{key_dupes:,}",
    )

    for notice in summary.get("notices", []):
        if "SYNTHETIC DEMO" not in notice:
            st.info(notice)

    st.subheader("Analysis Readiness")
    friendly = {
        "kmeans": "K-means Clustering (sole ML algorithm)",
        "decline_screening": "Possible Decline Screening (statistical, non-ML)",
    }
    ready_rows = [
        {
            "Analysis": label,
            "Status": (
                "Supported"
                if readiness.get(key, {}).get("supported")
                else "Disabled / Unavailable"
            ),
            "Details": readiness.get(key, {}).get("reason", ""),
            "Warnings": " | ".join(readiness.get(key, {}).get("warnings", [])) or "—",
        }
        for key, label in friendly.items()
    ]
    st.dataframe(pd.DataFrame(ready_rows), width="stretch", hide_index=True)

    st.subheader("Column Role Mapping")
    st.caption(
        "The backend infers initial roles dynamically from column names and types. "
        "Override any mapping below — no dataset schema is hard-coded."
    )
    all_cols = summary["all_columns"]
    num_cols = summary["numeric_columns"]
    opt_cols = ["(None)"] + all_cols
    opt_num = ["(None)"] + num_cols
    cur_map = summary["mapping"]

    def _idx(options: list[str], val: str | None) -> int:
        return options.index(val) if val in options else 0

    with st.form("mapping_form"):
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            species_col = st.selectbox(
                "Species / Taxon",
                opt_cols,
                index=_idx(opt_cols, cur_map.get("species_col")),
            )
            date_col = st.selectbox(
                "Date / Year", opt_cols, index=_idx(opt_cols, cur_map.get("date_col"))
            )
            location_col = st.selectbox(
                "Location / Site",
                opt_cols,
                index=_idx(opt_cols, cur_map.get("location_col")),
            )
        with mc2:
            count_col = st.selectbox(
                "Count / Abundance (numeric)",
                opt_num,
                index=_idx(opt_num, cur_map.get("count_col")),
            )
            effort_col = st.selectbox(
                "Survey Effort (numeric)",
                opt_num,
                index=_idx(opt_num, cur_map.get("effort_col")),
            )
            category_col = st.selectbox(
                "Taxon Group / Category",
                opt_cols,
                index=_idx(opt_cols, cur_map.get("category_col")),
            )
        with mc3:
            lat_col = st.selectbox(
                "Latitude (numeric)",
                opt_num,
                index=_idx(opt_num, cur_map.get("lat_col")),
            )
            lon_col = st.selectbox(
                "Longitude (numeric)",
                opt_num,
                index=_idx(opt_num, cur_map.get("lon_col")),
            )

        habitat_cols = st.multiselect(
            "Habitat / Environmental Indicator Columns",
            options=all_cols,
            default=[c for c in cur_map.get("habitat_cols", []) if c in all_cols],
        )
        water_cols = st.multiselect(
            "Water-related Environmental Indicator Columns (NOT pass/fail targets)",
            options=all_cols,
            default=[
                c for c in cur_map.get("water_indicator_cols", []) if c in all_cols
            ],
        )
        numeric_feature_cols = st.multiselect(
            "Numeric Features for K-means Clustering",
            options=num_cols,
            default=[
                c for c in cur_map.get("numeric_feature_cols", []) if c in num_cols
            ],
        )
        categorical_feature_cols = st.multiselect(
            "Categorical Features for K-means (low cardinality, observation-level)",
            options=all_cols,
            default=[
                c for c in cur_map.get("categorical_feature_cols", []) if c in all_cols
            ],
        )

        if st.form_submit_button(
            "Save Column Mapping & Refresh Readiness", type="primary"
        ):
            payload = {
                "species_col": None if species_col == "(None)" else species_col,
                "date_col": None if date_col == "(None)" else date_col,
                "location_col": None if location_col == "(None)" else location_col,
                "count_col": None if count_col == "(None)" else count_col,
                "effort_col": None if effort_col == "(None)" else effort_col,
                "category_col": None if category_col == "(None)" else category_col,
                "lat_col": None if lat_col == "(None)" else lat_col,
                "lon_col": None if lon_col == "(None)" else lon_col,
                "habitat_cols": habitat_cols,
                "water_indicator_cols": water_cols,
                "numeric_feature_cols": numeric_feature_cols,
                "categorical_feature_cols": categorical_feature_cols,
            }
            updated = api_post("/dataset/mapping", json_body=payload)
            if updated:
                st.session_state["dataset_summary"] = updated
                _clear_ui_analysis_state()
                st.success("Column mapping updated and cache cleared.")
                st.rerun()

    st.subheader("Columns & Missing Values")
    col_df = pd.DataFrame(summary["columns"])
    st.dataframe(col_df, width="stretch", hide_index=True)

    missing_nonzero = col_df[col_df["missing_count"] > 0]
    if not missing_nonzero.empty:
        fig_miss = px.bar(
            missing_nonzero.sort_values("missing_pct", ascending=True),
            x="missing_pct",
            y="name",
            orientation="h",
            title="Missing Values by Column (%)",
            labels={"missing_pct": "Missing (%)", "name": "Column"},
            color_discrete_sequence=["#0F766E"],
        )
        fig_miss.update_layout(height=max(260, 26 * len(missing_nonzero)))
        st.plotly_chart(fig_miss, width="stretch")

    if summary.get("date_coverage"):
        dc = summary["date_coverage"]
        st.caption(
            f"Date coverage (`{dc['column']}`): **{dc['min_date']}** to **{dc['max_date']}** | "
            f"Valid: {dc['valid_count']:,} | Missing/invalid: {dc['invalid_or_missing_count']:,} | "
            f"Year-only: {dc['year_only']}"
        )

    st.subheader("Preview (first 25 rows)")
    st.dataframe(
        pd.DataFrame(summary["preview"]), width="stretch", hide_index=True
    )


# ---------------------------------------------------------------------------
# Page 4: K-means Clustering (the sole ML engine, richly optimized)
# ---------------------------------------------------------------------------


def page_kmeans(summary: dict[str, Any]) -> None:
    st.header("K-means Clustering")
    st.caption(
        "The project's sole unsupervised ML algorithm — featuring **auto-k selection** "
        "(Silhouette + Calinski-Harabasz), **skew-aware log1p scaling**, **auto-named profiles**, "
        "**direct real-feature plots**, and **centroid-distance borderline review**."
    )
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["kmeans"]
    if not ready["supported"]:
        st.warning(f"K-means clustering is unavailable: {ready['reason']}")
        return

    cur_map = summary["mapping"]
    num_opts = summary["numeric_columns"]
    all_opts = summary["all_columns"]

    with st.expander("K-means Controls", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            unit_options = ["observations"]
            if cur_map.get("location_col"):
                unit_options.append("locations")
            if cur_map.get("date_col"):
                unit_options.append("time_periods")
            unit = st.selectbox("Clustering unit", unit_options)
            period_freq = st.selectbox(
                "Period granularity (time_periods)", ["M", "Q", "Y"], index=0
            )
        with c2:
            auto_k = st.toggle(
                "Auto-select optimal k",
                value=True,
                help="Picks the k in the sweep range with the highest Silhouette Score.",
            )
            n_clusters = st.slider(
                "Manual number of clusters (k)",
                min_value=2,
                max_value=12,
                value=3,
                disabled=auto_k,
            )
        with c3:
            compare_range = st.slider("Sweep k range", 2, 12, (2, 8))
            borderline_pct = st.slider(
                "Borderline distance percentile",
                min_value=80,
                max_value=99,
                value=95,
                help="Records at or above this distance percentile from their cluster center are flagged for review.",
            )
        with c4:
            log_skewed = st.checkbox(
                "log1p-transform skewed numerics",
                value=True,
                help="Prevents extreme right-skewed counts/efforts/turbidity from distorting Euclidean distances.",
            )
            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=99999,
                value=DEFAULT_RANDOM_SEED,
            )
            max_rows = st.number_input(
                "Max rows sampled",
                min_value=100,
                max_value=100000,
                value=15000,
                step=500,
            )

        sel_num = st.multiselect(
            "Numeric features (scaled with StandardScaler)",
            options=num_opts,
            default=[c for c in cur_map.get("numeric_feature_cols", []) if c in num_opts],
        )
        sel_cat = st.multiselect(
            "Categorical features (one-hot encoded, observation-level only)",
            options=all_opts,
            default=[
                c for c in cur_map.get("categorical_feature_cols", []) if c in all_opts
            ],
            disabled=(unit != "observations"),
        )

        if st.button("Run K-means Clustering", type="primary"):
            with st.spinner("Running optimized K-means clustering..."):
                res = api_post(
                    "/analysis/cluster",
                    json_body={
                        "numeric_cols": sel_num,
                        "categorical_cols": sel_cat if unit == "observations" else [],
                        "auto_k": bool(auto_k),
                        "n_clusters": None if auto_k else int(n_clusters),
                        "k_min": int(compare_range[0]),
                        "k_max": int(compare_range[1]),
                        "unit": unit,
                        "period_freq": period_freq,
                        "log_skewed": bool(log_skewed),
                        "borderline_percentile": float(borderline_pct),
                        "max_rows": int(max_rows),
                        "random_state": int(seed),
                    },
                )
            if res:
                st.session_state["last_kmeans"] = res
                # Invalidate cached dashboard/summary so they pick up the new K-means run
                st.session_state.pop("last_regional", None)
                st.session_state.pop("last_simple", None)

    res = st.session_state.get("last_kmeans")
    if not res:
        st.info(
            "Configure options above and click **Run K-means Clustering** "
            "(the Regional Dashboard also triggers a default auto-k run automatically)."
        )
        return

    _show_limit_note(res["interpretation_note"])
    if res.get("from_cache"):
        st.caption("Served from backend cache (no redundant retraining).")
    for n in res.get("notes", []):
        st.info(n)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Engine", res.get("algorithm", "KMeans"))
    m2.metric("Rows Clustered", f"{res['n_rows_clustered']:,}")
    m3.metric(
        "Selected k",
        f"{res['n_clusters']}",
        delta="auto" if res.get("auto_k_used") else "manual",
        delta_color="off",
    )
    m4.metric(
        "Silhouette",
        "N/A"
        if res.get("silhouette_score") is None
        else f"{res['silhouette_score']:.3f}",
    )
    m5.metric(
        "Calinski-Harabasz",
        "N/A"
        if res.get("calinski_harabasz") is None
        else f"{res['calinski_harabasz']:,.1f}",
    )
    m6.metric(
        "Borderline Rows",
        f"{res['borderline_count']:,}",
        delta=f"{res['borderline_pct']}%",
        delta_color="off",
    )

    # Optimal k evaluation curves
    if res.get("k_comparison"):
        kc_df = pd.DataFrame(res["k_comparison"])
        col_l, col_r = st.columns(2)
        with col_l:
            fig_el = px.line(
                kc_df,
                x="k",
                y="inertia",
                markers=True,
                title="Elbow Curve (Inertia vs. k — lower is tighter)",
                color_discrete_sequence=["#0F766E"],
            )
            fig_el.add_vline(
                x=res["n_clusters"],
                line_dash="dash",
                line_color="#D97706",
                annotation_text=f"k={res['n_clusters']}",
            )
            st.plotly_chart(fig_el, width="stretch")
        with col_r:
            if kc_df["silhouette_score"].notna().any():
                fig_sil = px.line(
                    kc_df,
                    x="k",
                    y="silhouette_score",
                    markers=True,
                    title="Silhouette Score vs. k (higher is better separated)",
                    color_discrete_sequence=["#D97706"],
                )
                fig_sil.add_vline(
                    x=res["n_clusters"],
                    line_dash="dash",
                    line_color="#0F766E",
                    annotation_text=f"selected k={res['n_clusters']}",
                )
                st.plotly_chart(fig_sil, width="stretch")

    # Direct Real-Feature Scatter Plot (no PCA!) + Feature Importance
    pts_df = pd.DataFrame(res["plot_points"])
    plot_feats = res.get("available_plot_features", [])
    feat_imp = res.get("feature_importance", [])

    sc_col, imp_col = st.columns([1.45, 1])
    with sc_col:
        st.subheader("Cluster Scatter Plot (Real Measurements)")
        if not pts_df.empty and plot_feats:
            def_x = res.get("default_plot_x") or plot_feats[0]
            def_y = res.get("default_plot_y") or plot_feats[0]
            ax1, ax2, ax3 = st.columns([1, 1, 1.1])
            with ax1:
                x_feat = st.selectbox(
                    "X-axis feature",
                    options=plot_feats,
                    index=plot_feats.index(def_x) if def_x in plot_feats else 0,
                    key="km_x_feat",
                )
            with ax2:
                y_feat = st.selectbox(
                    "Y-axis feature",
                    options=plot_feats,
                    index=plot_feats.index(def_y) if def_y in plot_feats else 0,
                    key="km_y_feat",
                )
            with ax3:
                color_choice = st.radio(
                    "Color points by",
                    ["Cluster group", "Typicality"],
                    horizontal=True,
                    key="km_color_mode",
                )

            hover_cols = [
                c
                for c in [
                    "cluster_name",
                    "typicality_label",
                    "centroid_distance",
                    summary["mapping"].get("species_col"),
                    summary["mapping"].get("location_col"),
                    summary["mapping"].get("date_col"),
                ]
                if c and c in pts_df.columns
            ]
            if color_choice == "Typicality":
                fig_sc = px.scatter(
                    pts_df,
                    x=x_feat,
                    y=y_feat,
                    color="typicality_label",
                    hover_data=hover_cols,
                    color_discrete_map={
                        "Core typical": "#0F766E",
                        "Moderate fit": "#D97706",
                        "Borderline (far from center)": "#DC2626",
                    },
                    title=f"{x_feat} vs. {y_feat} (by Centroid Distance)",
                )
            else:
                fig_sc = px.scatter(
                    pts_df,
                    x=x_feat,
                    y=y_feat,
                    color="cluster_name",
                    hover_data=hover_cols,
                    color_discrete_sequence=px.colors.qualitative.Safe,
                    title=f"{x_feat} vs. {y_feat} (with Cluster Medians)",
                )
                # Overlay cluster medians (unscaled centers) as clear X markers
                cent_df = pd.DataFrame(res.get("centroids_unscaled", []))
                if (
                    not cent_df.empty
                    and x_feat in cent_df.columns
                    and y_feat in cent_df.columns
                ):
                    fig_sc.add_trace(
                        go.Scatter(
                            x=cent_df[x_feat],
                            y=cent_df[y_feat],
                            mode="markers",
                            name="Cluster center (median)",
                            text=cent_df["cluster_name"],
                            marker=dict(
                                symbol="x",
                                size=14,
                                color="#0F172A",
                                line=dict(width=2, color="#FFFFFF"),
                            ),
                        )
                    )
            fig_sc.update_layout(
                height=440,
                legend=dict(
                    orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5
                ),
            )
            st.plotly_chart(fig_sc, width="stretch")
        else:
            st.info("No numeric features available for 2D scatter plotting.")

    with imp_col:
        st.subheader("Features Separating Clusters")
        st.caption("Between-cluster variance share (η², %)")
        if feat_imp:
            fi_df = pd.DataFrame(feat_imp).sort_values(
                "separation_pct", ascending=True
            )
            fig_fi = px.bar(
                fi_df,
                x="separation_pct",
                y="feature",
                orientation="h",
                text="separation_pct",
                color_discrete_sequence=["#0F766E"],
                labels={"separation_pct": "Separation (%)", "feature": "Feature"},
            )
            fig_fi.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_fi.update_layout(
                height=440, xaxis=dict(range=[0, 110]), margin=dict(l=0, r=20, t=10)
            )
            st.plotly_chart(fig_fi, width="stretch")
        else:
            st.info("No numeric separation scores computed.")

    # Cluster profiles table
    st.subheader("Cluster Summary Profiles (Original Unscaled Units)")
    prof_rows = []
    for p in res.get("cluster_profiles", []):
        row: dict[str, Any] = {
            "Cluster": p["cluster_name"],
            "Count": p["count"],
            "Share (%)": p["share_pct"],
            "Borderline": p["borderline_count"],
            "Avg Dist": p["mean_centroid_distance"],
        }
        for feat, val in p.get("numeric_medians", {}).items():
            row[f"{feat} (med)"] = val
        for cat_col, top_list in p.get("top_categories", {}).items():
            row[f"Top {cat_col}"] = ", ".join(
                f"{t['value']} ({t['count']})" for t in top_list[:2]
            )
        prof_rows.append(row)
    st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

    # Centroid-distance borderline review section
    st.divider()
    st.subheader("Centroid-Distance Review (Records Farthest from Their Cluster Center)")
    d_l, d_r = st.columns([1, 1.2])
    with d_l:
        hist_df = pd.DataFrame(res.get("distance_histogram", []))
        if not hist_df.empty:
            fig_h = px.bar(
                hist_df,
                x="bin_center",
                y="count",
                title=f"Distance to Cluster Center (borderline ≥ {res['borderline_threshold']:.2f})",
                labels={"bin_center": "Euclidean distance (scaled)", "count": "Rows"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_h.add_vline(
                x=res["borderline_threshold"],
                line_dash="dash",
                line_color="#DC2626",
                annotation_text=f"p{res['borderline_percentile']:.0f}",
            )
            st.plotly_chart(fig_h, width="stretch")
    with d_r:
        if res.get("borderline_by_location"):
            st.markdown("**Borderline Concentration by Location**")
            st.dataframe(
                pd.DataFrame(res["borderline_by_location"]),
                width="stretch",
                hide_index=True,
                height=310,
            )

    b_df = pd.DataFrame(res.get("borderline_records", []))
    if not b_df.empty:
        st.markdown("**Top Borderline Records for Manual Verification**")
        st.dataframe(b_df, width="stretch", hide_index=True)

    if res.get("dropped_cols"):
        st.caption(f"Dropped features: {res['dropped_cols']}")
    if res.get("imputed_counts"):
        st.caption(f"Median/missing imputations applied: {res['imputed_counts']}")
    if res.get("log_transformed_cols"):
        st.caption(f"log1p-transformed skewed features: {res['log_transformed_cols']}")

    dl1, dl2 = st.columns(2)
    assign_df = pd.DataFrame(res.get("assignments_full", []))
    with dl1:
        if not assign_df.empty:
            st.download_button(
                "Download Cluster Assignments (CSV)",
                data=_df_to_csv_bytes(assign_df),
                file_name="kmeans_cluster_assignments.csv",
                mime="text/csv",
                width="stretch",
            )
    with dl2:
        if not b_df.empty:
            st.download_button(
                "Download Borderline Records (CSV)",
                data=_df_to_csv_bytes(b_df),
                file_name="kmeans_borderline_records.csv",
                mime="text/csv",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# Page 5: Possible Decline Screening (statistical, non-ML)
# ---------------------------------------------------------------------------


def page_trends(summary: dict[str, Any]) -> None:
    st.header("Possible Decline Screening")
    st.caption(
        "Non-ML **statistical temporal check** (early→late % change + Spearman rank correlation). "
        "Requires repeated observations across at least 2 distinct time periods."
    )
    _show_demo_banner_if_needed(summary)
    ready = summary["analysis_readiness"]["decline_screening"]
    if not ready["supported"]:
        st.warning(f"Decline screening unavailable: {ready['reason']}")
        return

    st.success(f"Status: {ready['reason']}")
    for w in ready.get("warnings", []):
        st.warning(w)

    with st.expander("Screening Parameters", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            freq = st.selectbox(
                "Aggregation period",
                ["M", "Q", "Y"],
                format_func=lambda f: {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}[
                    f
                ],
            )
        with c2:
            min_periods = st.slider("Min non-empty periods per series", 2, 12, 4)
        with c3:
            decline_thresh = st.slider("Early→late drop threshold (%)", 10, 70, 20, step=5)

        cur_trends = st.session_state.get("last_trends")
        sp_opts = ["All"] + (
            cur_trends.get("filter_options", {}).get("species", [])
            if cur_trends
            else []
        )
        loc_opts = ["All"] + (
            cur_trends.get("filter_options", {}).get("locations", [])
            if cur_trends
            else []
        )
        fc1, fc2 = st.columns(2)
        with fc1:
            sp_filter = st.selectbox("Filter species (optional)", options=sp_opts)
        with fc2:
            loc_filter = st.selectbox("Filter location (optional)", options=loc_opts)

        if st.button("Run Possible Decline Screening", type="primary"):
            with st.spinner("Screening temporal observation patterns..."):
                params: dict[str, Any] = {
                    "freq": freq,
                    "min_periods": int(min_periods),
                    "decline_threshold_pct": float(decline_thresh),
                }
                if sp_filter != "All":
                    params["species_filter"] = sp_filter
                if loc_filter != "All":
                    params["location_filter"] = loc_filter
                res = api_get("/analysis/trends", params=params)
            if res:
                st.session_state["last_trends"] = res
                st.session_state.pop("last_regional", None)

    res = st.session_state.get("last_trends")
    if not res:
        st.info(
            "Click **Run Possible Decline Screening** to inspect temporal trends and data-quality checks."
        )
        return
    if not res.get("supported"):
        st.warning(res.get("reason", "Temporal screening unavailable."))
        return

    _show_limit_note(res["interpretation_note"])
    for w in res.get("warnings", []):
        st.warning(w)

    span = res["observation_span"]
    dq = res["data_quality"]
    eff = dq["effort_summary"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Observation Period", f"{span['start']} → {span['end']}")
    m2.metric("Granularity", res["granularity_label"])
    m3.metric(
        "Observed / Expected Periods",
        f"{res['distinct_periods_observed']} / {res['expected_periods_in_span']}",
    )
    m4.metric("Period Gaps", f"{dq['missing_period_gaps_count']}")
    st.caption(f"**Units displayed:** {res['metric_unit']}")

    ov_df = pd.DataFrame(res["overall_series"])
    if not ov_df.empty:
        fig_ov = px.line(
            ov_df,
            x="period",
            y="total_value",
            markers=True,
            title=f"Aggregate Reported Observations ({res['granularity_label']})",
            labels={"period": "Period", "total_value": res["metric_unit"]},
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_ov, width="stretch")

        if res.get("has_effort_normalization"):
            col_a, col_b = st.columns(2)
            with col_a:
                fig_rate = px.line(
                    ov_df,
                    x="period",
                    y="rate_per_effort",
                    markers=True,
                    title=f"Effort-Normalized Rate ({res['metric_unit']} / {eff['effort_column']})",
                    labels={
                        "period": "Period",
                        "rate_per_effort": "Rate per unit effort",
                    },
                    color_discrete_sequence=["#D97706"],
                )
                st.plotly_chart(fig_rate, width="stretch")
            with col_b:
                fig_eff = px.bar(
                    ov_df,
                    x="period",
                    y="total_effort",
                    title=f"Survey Effort per Period ({eff['effort_column']})",
                    labels={"period": "Period", "total_effort": "Total effort"},
                    color_discrete_sequence=["#475569"],
                )
                st.plotly_chart(fig_eff, width="stretch")
        else:
            fig_rec = px.bar(
                ov_df,
                x="period",
                y="record_count",
                title="Observation Records per Period (Survey Effort Proxy Check)",
                labels={"period": "Period", "record_count": "Record count"},
                color_discrete_sequence=["#475569"],
            )
            st.plotly_chart(fig_rec, width="stretch")

    sp_ts_df = pd.DataFrame(res["species_time_series"])
    if not sp_ts_df.empty:
        y_col = (
            "rate_per_effort"
            if (
                res.get("has_effort_normalization")
                and sp_ts_df["rate_per_effort"].notna().any()
            )
            else "total_value"
        )
        y_lbl = (
            "Rate per unit effort" if y_col == "rate_per_effort" else res["metric_unit"]
        )
        fig_sp = px.line(
            sp_ts_df,
            x="period",
            y=y_col,
            color="species",
            markers=True,
            title=f"Species Trends Over Time ({y_lbl})",
            labels={"period": "Period", y_col: y_lbl},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        st.plotly_chart(fig_sp, width="stretch")

    if res.get("seasonality"):
        seas_df = pd.DataFrame(res["seasonality"])
        fig_s = px.bar(
            seas_df,
            x="month",
            y="total_value",
            title="Seasonal Distribution by Calendar Month",
            labels={"month": "Month", "total_value": res["metric_unit"]},
            color_discrete_sequence=["#0F766E"],
        )
        st.plotly_chart(fig_s, width="stretch")

    st.subheader("Data-Quality & Bias Diagnostics")
    st.write(
        f"- **Missing/unparseable dates excluded:** {dq['missing_or_invalid_dates']:,}\n"
        f"- **Exact duplicate rows:** {dq['exact_duplicate_rows_in_dataset']:,}\n"
        f"- **Species-date-location duplicates:** {dq['species_date_location_duplicates']}\n"
        f"- **Missing calendar period gaps:** {dq['missing_period_gaps_count']}"
        + (
            f" (sample: {', '.join(dq['missing_period_gaps_sample'][:10])})"
            if dq["missing_period_gaps_sample"]
            else ""
        )
        + f"\n- **Survey effort note:** {eff['note']}"
    )

    st.subheader("Species-Level Screening Table")
    st.dataframe(
        pd.DataFrame(res["species_signals"]),
        width="stretch",
        hide_index=True,
    )

    if res.get("species_location_signals"):
        st.subheader("Species × Location Screening Table")
        sl_df = pd.DataFrame(res["species_location_signals"])
        st.dataframe(sl_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Species-Location Screening (CSV)",
            data=_df_to_csv_bytes(sl_df),
            file_name="possible_decline_screening.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page 6: Conservation Support Brief
# ---------------------------------------------------------------------------


def page_brief(summary: dict[str, Any]) -> None:
    st.header("Conservation-Support Brief")
    _show_demo_banner_if_needed(summary)
    st.caption(
        "Synthesizes cached **K-means Clustering** and optional statistical trend results, "
        "strictly separating observed data summaries from cautious follow-up suggestions."
    )

    if st.button("Generate / Refresh Conservation Brief", type="primary"):
        res = api_post("/analysis/conservation-brief")
        if res:
            st.session_state["last_brief"] = res

    brief = st.session_state.get("last_brief")
    if not brief:
        with st.spinner("Generating conservation brief..."):
            brief = api_post("/analysis/conservation-brief")
            if brief:
                st.session_state["last_brief"] = brief

    if not brief:
        st.info("Could not generate brief. Ensure the backend is running.")
        return

    st.write(
        "Analyses included: "
        + (
            ", ".join(brief["analyses_included"])
            if brief["analyses_included"]
            else "Dataset summary only"
        )
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Observed Data Summaries (Factual)")
        for item in brief["observed_data_summaries"]:
            st.markdown(f"- {item}")

        if brief.get("cluster_highlights"):
            st.subheader("K-means Groups & Key Signals")
            for item in brief["cluster_highlights"]:
                st.markdown(f"- {item}")

        if brief.get("environmental_cooccurrences"):
            st.subheader("Environmental & Water Indicator Co-occurrences")
            for item in brief["environmental_cooccurrences"]:
                st.markdown(f"- {item}")

    with col_r:
        st.subheader("Suggested Follow-Up Actions (Cautious)")
        for item in brief["suggested_follow_up_actions"]:
            st.markdown(f"- {item}")

        if brief.get("sites_to_monitor_candidates"):
            st.subheader("Sites That May Merit Closer Monitoring")
            st.dataframe(
                pd.DataFrame(brief["sites_to_monitor_candidates"]),
                width="stretch",
                hide_index=True,
            )

        st.subheader("Questions for a Conservation Specialist")
        for q in brief["specialist_questions"]:
            st.markdown(f"- {q}")

    st.subheader("Explicit Limitations")
    for lim in brief["limitations"]:
        st.warning(lim)

    md_lines = ["# Conservation-Support Brief (K-means Clustering)", ""]
    if brief.get("is_synthetic_demo"):
        md_lines.extend(
            ["> **WARNING: SYNTHETIC DEMO DATA ONLY — NOT REAL OBSERVATIONS.**", ""]
        )
    md_lines.extend(
        [
            "## Observed Data Summaries",
            *[f"- {x}" for x in brief["observed_data_summaries"]],
            "",
        ]
    )
    if brief.get("cluster_highlights"):
        md_lines.extend(
            [
                "## K-means Groups & Key Signals",
                *[f"- {x}" for x in brief["cluster_highlights"]],
                "",
            ]
        )
    if brief.get("sites_to_monitor_candidates"):
        md_lines.extend(
            [
                "## Sites Meriting Review",
                *[
                    f"- **{s['site']}**: {s['reason']} ({s['source_analysis']})"
                    for s in brief["sites_to_monitor_candidates"]
                ],
                "",
            ]
        )
    if brief.get("environmental_cooccurrences"):
        md_lines.extend(
            [
                "## Environmental & Water Indicators",
                *[f"- {x}" for x in brief["environmental_cooccurrences"]],
                "",
            ]
        )
    md_lines.extend(
        [
            "## Suggested Follow-Up Actions",
            *[f"- {x}" for x in brief["suggested_follow_up_actions"]],
            "",
        ]
    )
    md_lines.extend(
        [
            "## Questions for a Conservation Specialist",
            *[f"- {x}" for x in brief["specialist_questions"]],
            "",
        ]
    )
    md_lines.extend(["## Limitations", *[f"- {x}" for x in brief["limitations"]], ""])

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Brief (Markdown)",
            data="\n".join(md_lines).encode("utf-8"),
            file_name="conservation_support_brief.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Download Brief (JSON)",
            data=json.dumps(brief, indent=2).encode("utf-8"),
            file_name="conservation_support_brief.json",
            mime="application/json",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    page, summary = render_sidebar()
    if summary is None:
        st.header("Species Monitoring — K-means Clustering Workbench")
        st.info(
            "Start the FastAPI backend and ensure a CSV is selected in the sidebar "
            "(either a local/Kaggle file in `data/` or the clearly labeled synthetic demo `load.csv`)."
        )
        return

    dispatch = {
        "Regional Dashboard": page_regional_dashboard,
        "Simple Summary": page_simple_summary,
        "Overview & Mapping": page_overview,
        "K-means Clustering": page_kmeans,
        "Possible Decline Screening": page_trends,
        "Conservation Support Brief": page_brief,
    }
    dispatch[page](summary)


if __name__ == "__main__":
    main()
