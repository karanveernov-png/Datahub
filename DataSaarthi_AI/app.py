"""DataSaarthi AI — No-Code Data Storyteller (Streamlit Application).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from html import escape as html_escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import (
    ChartSpec,
    build_plotly_figure,
    pick_primary_metric,
    recommend_charts,
)
from src.filters import FilterSpec, apply_filters, get_filterable_categoricals
from src.groq_search import AVAILABLE_MODELS, DEFAULT_MODEL, ask_groq, build_dataset_context
from src.insights import generate_insights
from src.loader import DataLoadError, load_csv_file
from src.narrative import build_narrative
from src.nl_query import answer_question, example_questions
from src.pdf_report import generate_one_page_pdf
from src.profiler import parse_date_column, profile_dataframe
from src.sample_data import DATASET_METADATA, ensure_sample_csvs, load_sample_dataset

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"


# ---------------- CACHED WRAPPERS (performance) ----------------
# These wrap otherwise-pure src/ functions with Streamlit's data cache so that
# repeated Streamlit reruns (every widget interaction reruns the whole script)
# don't redo expensive profiling / insight / chart-recommendation work on data
# that hasn't changed. The src/ modules themselves stay Streamlit-free so they
# remain independently unit-testable (see CLAUDE_HANDOFF.md design contracts).
@st.cache_resource(show_spinner=False)
def _cached_ensure_sample_csvs(data_dir_str: str) -> dict[str, Path]:
    """Write the synthetic demo CSVs to disk once per server process instead
    of regenerating + rewriting them on every single rerun/interaction."""
    return ensure_sample_csvs(Path(data_dir_str))


@st.cache_data(show_spinner=False)
def _cached_profile_dataframe(df: pd.DataFrame):
    return profile_dataframe(df)


@st.cache_data(show_spinner=False)
def _cached_generate_insights(df: pd.DataFrame, profile, primary_metric: str | None):
    return generate_insights(df, profile, primary_metric=primary_metric)


@st.cache_data(show_spinner=False)
def _cached_recommend_charts(df: pd.DataFrame, profile):
    return recommend_charts(df, profile)


@st.cache_data(show_spinner=False)
def _cached_load_sample_dataset(key: str):
    return load_sample_dataset(key)

st.set_page_config(
    page_title="DataSaarthi AI — No-Code Data Storyteller",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    """Apply clean, professional light-theme styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .ds-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.6rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
        }
        .ds-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .ds-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.96rem;
        }
        .ds-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .ds-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .ds-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .ds-kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.2rem;
        }
        .ds-insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
        }
        .ds-insight-tag {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #1D4ED8;
            background: #EFF6FF;
            padding: 0.12rem 0.5rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }
        .ds-insight-title {
            font-weight: 700;
            color: #0F172A;
            font-size: 0.95rem;
            margin-bottom: 0.2rem;
        }
        .ds-insight-body {
            color: #334155;
            font-size: 0.88rem;
            margin-bottom: 0.2rem;
        }
        .ds-insight-ev {
            color: #64748B;
            font-size: 0.78rem;
        }
        .ds-ai-card {
            background: #F5F3FF;
            border: 1px solid #DDD6FE;
            border-left: 4px solid #8B5CF6;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-top: 0.4rem;
            color: #2E1065;
            font-size: 0.92rem;
        }
        .ds-ai-badge {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #6D28D9;
            background: #EDE9FE;
            padding: 0.12rem 0.5rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .ds-synth-badge {
            display: inline-block;
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #F59E0B;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            margin-left: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "is_synthetic": False,
        "load_meta": {},
        "load_warnings": [],
        "nl_question": "",
        "filter_reset_counter": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_demo(key: str) -> None:
    df, meta = _cached_load_sample_dataset(key)
    st.session_state["raw_df"] = df
    st.session_state["dataset_name"] = meta["name"]
    st.session_state["is_synthetic"] = True
    st.session_state["load_meta"] = {
        "encoding": "utf-8",
        "delimiter": ",",
        "description": meta["description"],
    }
    st.session_state["load_warnings"] = []
    st.session_state["nl_question"] = ""
    st.session_state["last_upload_sig"] = None
    st.session_state["filter_reset_counter"] += 1


def _reset_all() -> None:
    st.session_state["raw_df"] = None
    st.session_state["dataset_name"] = None
    st.session_state["is_synthetic"] = False
    st.session_state["load_meta"] = {}
    st.session_state["load_warnings"] = []
    st.session_state["nl_question"] = ""
    st.session_state["filter_reset_counter"] += 1


def _render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="ds-kpi-card">
            <div class="ds-kpi-label">{label}</div>
            <div class="ds-kpi-value">{value}</div>
            <div class="ds-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    st.markdown(
        """
        <div class="ds-hero">
            <h1>DataSaarthi AI — No-Code Data Storyteller</h1>
            <p>Upload any CSV or launch a built-in demo dataset to automatically profile data quality,
            explore interactive Plotly visuals, ask natural-language questions, and export a 1-page executive PDF brief — 100% locally with zero API keys.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**1. Upload & Profile**\nAuto-detects types, missing values (never silently zero-filled), duplicates, constant columns, and IQR outliers.")
    with c2:
        st.info("**2. Explore & Ask**\nSmart Plotly chart recommendations, global filters, and validated pandas answers to plain-English questions.")
    with c3:
        st.info("**3. Evidence-Backed Story & PDF**\nEvery number is computed from your filtered data, with explicit caveats and a 1-click executive PDF report.")

    st.subheader("Quick-Start with a Built-In Demo Dataset")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**{DATASET_METADATA['business_sales']['name']}**")
        st.caption(DATASET_METADATA["business_sales"]["description"])
        if st.button("Load Business Sales Demo", type="primary", use_container_width=True):
            _load_demo("business_sales")
            st.rerun()
    with col_b:
        st.markdown(f"**{DATASET_METADATA['college_club_attendance']['name']}**")
        st.caption(DATASET_METADATA["college_club_attendance"]["description"])
        if st.button("Load College Club Attendance Demo", type="primary", use_container_width=True):
            _load_demo("college_club_attendance")
            st.rerun()


def main() -> None:
    _inject_styles()
    _init_session_state()
    sample_paths = _cached_ensure_sample_csvs(str(DATA_DIR))

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("## 📊 DataSaarthi AI")
        st.caption("Local No-Code Data Storyteller • Core features need no API keys")

        uploaded = st.file_uploader(
            "Upload CSV File",
            type=["csv", "tsv", "txt"],
            help="Supports UTF-8, Windows-1252, Latin-1 and comma/semicolon/tab/pipe delimiters.",
        )
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("last_upload_sig") != file_sig:
                try:
                    res = load_csv_file(uploaded, source_name=uploaded.name)
                    st.session_state["raw_df"] = res.df
                    st.session_state["dataset_name"] = res.source_name
                    st.session_state["is_synthetic"] = False
                    st.session_state["load_meta"] = {
                        "encoding": res.encoding,
                        "delimiter": res.delimiter,
                    }
                    st.session_state["load_warnings"] = res.warnings
                    st.session_state["last_upload_sig"] = file_sig
                    st.session_state["filter_reset_counter"] += 1
                except DataLoadError as exc:
                    st.error(str(exc))

        with st.expander("Built-In Synthetic Demo Datasets", expanded=st.session_state["raw_df"] is None):
            if st.button("📈 Business Sales (Synthetic)", use_container_width=True):
                _load_demo("business_sales")
                st.rerun()
            if st.button("🎓 College Club Attendance (Synthetic)", use_container_width=True):
                _load_demo("college_club_attendance")
                st.rerun()
            st.divider()
            st.caption("Download raw sample CSVs:")
            for key, label in [
                ("business_sales", "Download Business Sales CSV"),
                ("college_club_attendance", "Download Club Attendance CSV"),
            ]:
                path = sample_paths[key]
                st.download_button(
                    label=label,
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="text/csv",
                    use_container_width=True,
                )

        with st.expander("⚡ Groq AI Search Settings (Optional)", expanded=False):
            st.caption(
                "Powers the generative 'Ask in Plain English' assistant on the "
                "Ask Your Data page. Everything else in DataSaarthi AI keeps working "
                "with zero API keys, including the validated pandas Q&A engine."
            )
            key_input = st.text_input(
                "Groq API Key",
                value=st.session_state.get("groq_api_key", ""),
                type="password",
                placeholder="gsk_...",
                help="Get a free key at console.groq.com/keys. Kept only in this "
                "browser session's memory — never written to disk or logged.",
            )
            st.session_state["groq_api_key"] = key_input

            model_options = list(AVAILABLE_MODELS) + ["Custom model name..."]
            current_model = st.session_state.get("groq_model", DEFAULT_MODEL)
            default_idx = (
                model_options.index(current_model) if current_model in AVAILABLE_MODELS else len(AVAILABLE_MODELS)
            )
            model_choice = st.selectbox("Model", options=model_options, index=default_idx)
            if model_choice == "Custom model name...":
                model_choice = st.text_input(
                    "Custom Groq model name",
                    value=current_model if current_model not in AVAILABLE_MODELS else "",
                    placeholder="e.g. llama-3.1-70b-versatile",
                )
            st.session_state["groq_model"] = model_choice.strip() if model_choice else DEFAULT_MODEL
            if not (st.session_state.get("groq_api_key") or os.environ.get("GROQ_API_KEY")):
                st.caption("No key set yet — you can still use every other feature normally.")

        if st.session_state["raw_df"] is not None:
            st.divider()
            page = st.radio(
                "Navigate",
                [
                    "Overview & Story",
                    "Visual Explorer",
                    "Ask Your Data",
                    "Data Profile & Preview",
                ],
            )
            st.divider()
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                if st.button("Reset Filters", use_container_width=True):
                    st.session_state["filter_reset_counter"] += 1
                    st.rerun()
            with col_r2:
                if st.button("Clear Data", use_container_width=True):
                    st.session_state["last_upload_sig"] = None
                    _reset_all()
                    st.rerun()
        else:
            page = "Overview & Story"

    # ---------------- MAIN CONTENT ----------------
    raw_df: pd.DataFrame | None = st.session_state["raw_df"]
    if raw_df is None:
        _render_empty_state()
        return

    raw_profile = _cached_profile_dataframe(raw_df)
    reset_token = st.session_state["filter_reset_counter"]

    # ---------------- GLOBAL FILTERS (SIDEBAR) ----------------
    with st.sidebar:
        st.markdown("### Active Filters")
        numeric_options = [c for c in raw_profile.numeric_cols if c not in raw_profile.constant_cols]
        default_metric = pick_primary_metric(raw_profile)
        selected_metric = None
        if numeric_options:
            default_idx = numeric_options.index(default_metric) if default_metric in numeric_options else 0
            selected_metric = st.selectbox(
                "Primary Metric",
                options=numeric_options,
                index=default_idx,
                key=f"metric_sel_{reset_token}",
            )

        date_col = raw_profile.date_cols[0] if raw_profile.date_cols else None
        date_range = None
        if date_col:
            parsed_dates = parse_date_column(raw_df, date_col).dropna()
            if not parsed_dates.empty:
                min_d = parsed_dates.min().date()
                max_d = parsed_dates.max().date()
                if min_d < max_d:
                    picked = st.date_input(
                        f"Date Range ({date_col})",
                        value=(min_d, max_d),
                        min_value=min_d,
                        max_value=max_d,
                        key=f"date_rng_{reset_token}",
                    )
                    if isinstance(picked, tuple) and len(picked) == 2:
                        date_range = picked

        cat_filters: dict[str, list[str]] = {}
        for cat_col in get_filterable_categoricals(raw_profile, max_cols=3):
            vals = sorted(raw_df[cat_col].dropna().astype(str).unique().tolist())
            if raw_df[cat_col].isna().any():
                vals.append("(Missing)")
            selected_vals = st.multiselect(
                f"Filter {cat_col}",
                options=vals,
                default=[],
                key=f"cat_{cat_col}_{reset_token}",
            )
            if selected_vals:
                cat_filters[cat_col] = selected_vals

        num_range = None
        exclude_missing_num = False
        if selected_metric:
            s_num = pd.to_numeric(raw_df[selected_metric], errors="coerce").dropna()
            if not s_num.empty and float(s_num.min()) < float(s_num.max()):
                lo, hi = float(s_num.min()), float(s_num.max())
                picked_num = st.slider(
                    f"Range ({selected_metric})",
                    min_value=lo,
                    max_value=hi,
                    value=(lo, hi),
                    key=f"num_rng_{selected_metric}_{reset_token}",
                )
                if picked_num != (lo, hi):
                    num_range = picked_num
            if raw_df[selected_metric].isna().any():
                exclude_missing_num = st.checkbox(
                    f"Exclude rows with missing {selected_metric}",
                    value=False,
                    key=f"ex_na_{selected_metric}_{reset_token}",
                )

    filter_spec = FilterSpec(
        date_col=date_col,
        date_range=date_range,
        categorical_filters=cat_filters,
        numeric_col=selected_metric,
        numeric_range=num_range,
        exclude_missing_numeric=exclude_missing_num,
    )
    filtered_df = apply_filters(raw_df, filter_spec)
    active_filter_notes = filter_spec.describe()

    filtered_profile = _cached_profile_dataframe(filtered_df)
    insights = _cached_generate_insights(filtered_df, filtered_profile, selected_metric)
    narrative = build_narrative(
        dataset_name=st.session_state["dataset_name"] or "Dataset",
        filtered_df=filtered_df,
        total_unfiltered_rows=len(raw_df),
        profile=filtered_profile,
        insights=insights,
        active_filters=active_filter_notes,
        is_synthetic=st.session_state["is_synthetic"],
    )

    # Top Header Bar
    badge_html = '<span class="ds-synth-badge">SYNTHETIC DEMO DATA</span>' if st.session_state["is_synthetic"] else ""
    st.markdown(
        f"<h2 style='margin-bottom:0.15rem;'>{st.session_state['dataset_name']}{badge_html}</h2>",
        unsafe_allow_html=True,
    )
    scope_caption = f"Showing **{len(filtered_df):,}** of **{len(raw_df):,}** rows • **{filtered_df.shape[1]}** columns"
    if active_filter_notes:
        scope_caption += " • Active filters: " + " | ".join(active_filter_notes)
    st.caption(scope_caption)

    for warn in st.session_state.get("load_warnings", []):
        st.warning(warn)

    # KPI Row (shown on Overview & Visual Explorer)
    if page in ("Overview & Story", "Visual Explorer"):
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _render_kpi_card(
                "Filtered Rows",
                f"{len(filtered_df):,}",
                f"of {len(raw_df):,} total ({len(filtered_df)/max(len(raw_df),1)*100:.0f}%)",
            )
        with k2:
            m_name = insights.primary_metric or "Metric"
            m_tot = f"{insights.kpis['metric_total']:,.2f}" if insights.kpis.get("metric_total") is not None else "N/A"
            _render_kpi_card(
                f"Total {m_name}",
                m_tot,
                f"{insights.kpis['metric_non_null']:,} non-null | {insights.kpis['metric_missing']} missing",
            )
        with k3:
            m_avg = f"{insights.kpis['metric_mean']:,.2f}" if insights.kpis.get("metric_mean") is not None else "N/A"
            m_med = f"{insights.kpis['metric_median']:,.2f}" if insights.kpis.get("metric_median") is not None else "N/A"
            _render_kpi_card(f"Average {m_name}", m_avg, f"Median: {m_med}")
        with k4:
            if insights.period_comparison is not None:
                pc = insights.period_comparison
                pct_str = f"{pc.pct_change:+.1f}%" if pc.pct_change is not None else "N/A"
                _render_kpi_card(
                    "Latest MoM Change",
                    pct_str,
                    f"{pc.latest_period} vs {pc.previous_period}",
                )
            else:
                _render_kpi_card(
                    "Data Completeness",
                    f"{100.0 - filtered_profile.total_missing_pct:.1f}%",
                    f"{filtered_profile.duplicate_rows} duplicate row(s)",
                )
        st.write("")

    # ---------------- PAGE 1: OVERVIEW & STORY ----------------
    if page == "Overview & Story":
        left_col, right_col = st.columns([1.35, 1.0], gap="large")
        with left_col:
            st.subheader("Evidence-Backed Data Story")
            st.markdown(narrative.to_markdown())

            st.subheader("Export Deliverables")
            exp1, exp2 = st.columns(2)
            with exp1:
                pdf_bytes = generate_one_page_pdf(
                    dataset_name=st.session_state["dataset_name"] or "Dataset",
                    filtered_df=filtered_df,
                    total_unfiltered_rows=len(raw_df),
                    profile=filtered_profile,
                    insights=insights,
                    narrative=narrative,
                    active_filters=active_filter_notes,
                    is_synthetic=st.session_state["is_synthetic"],
                )
                st.download_button(
                    label="📄 Download 1-Page Executive PDF",
                    data=pdf_bytes,
                    file_name="DataSaarthi_Executive_Brief.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
            with exp2:
                csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Filtered CSV",
                    data=csv_bytes,
                    file_name="DataSaarthi_Filtered_Data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with right_col:
            st.subheader("Deterministic Key Findings")
            for ins in insights.insights:
                st.markdown(
                    f"""
                    <div class="ds-insight-card">
                        <div class="ds-insight-tag">{ins.category}</div>
                        <div class="ds-insight-title">{ins.title}</div>
                        <div class="ds-insight-body">{ins.detail}</div>
                        <div class="ds-insight-ev">{ins.evidence}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Quick preview chart at bottom of Overview
        recs = _cached_recommend_charts(filtered_df, filtered_profile)
        if recs:
            st.subheader("Primary Visual Highlight")
            fig = build_plotly_figure(filtered_df, recs[0], date_cols=filtered_profile.date_cols)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)

    # ---------------- PAGE 2: VISUAL EXPLORER ----------------
    elif page == "Visual Explorer":
        recs = _cached_recommend_charts(filtered_df, filtered_profile)
        st.subheader("Recommended Visuals")
        if not recs:
            st.info("No charts can be generated for the current filtered data.")
        else:
            rec_labels = [f"{r.chart_type.title()}: {r.title}" for r in recs]
            chosen_idx = st.selectbox(
                "Start from an auto-recommended chart",
                options=list(range(len(recs))),
                format_func=lambda i: rec_labels[i],
            )
            base_spec = recs[chosen_idx]
            st.caption(f"Why recommended: {base_spec.reason}")

            all_cols = list(filtered_df.columns)
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                chart_types = ["bar", "line", "histogram", "scatter", "box"]
                c_type = st.selectbox("Chart Type", chart_types, index=chart_types.index(base_spec.chart_type))
            with c2:
                x_idx = all_cols.index(base_spec.x) if base_spec.x in all_cols else 0
                x_col = st.selectbox("X-Axis", all_cols, index=x_idx)
            with c3:
                y_opts = ["(None / Count)"] + all_cols
                y_idx = y_opts.index(base_spec.y) if base_spec.y in y_opts else 0
                y_pick = st.selectbox("Y-Axis", y_opts, index=y_idx)
                y_col = None if y_pick == "(None / Count)" else y_pick
            with c4:
                color_opts = ["(None)"] + [c for c in filtered_profile.categorical_cols + filtered_profile.boolean_cols]
                col_idx = color_opts.index(base_spec.color) if base_spec.color in color_opts else 0
                color_pick = st.selectbox("Group / Color", color_opts, index=col_idx)
                color_col = None if color_pick == "(None)" else color_pick
            with c5:
                agg_opts = ["sum", "mean", "median", "count", "none"]
                agg_idx = agg_opts.index(base_spec.agg) if base_spec.agg in agg_opts else 0
                agg_choice = st.selectbox("Aggregation", agg_opts, index=agg_idx)

            custom_spec = ChartSpec(
                chart_type=c_type,
                x=x_col,
                y=y_col,
                color=color_col,
                agg=agg_choice,
                title=f"{c_type.title()}: {y_col or 'Count'} by {x_col}" if c_type != "histogram" else f"Distribution of {x_col}",
            )
            fig = build_plotly_figure(filtered_df, custom_spec, date_cols=filtered_profile.date_cols)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("This combination of chart type and columns has no plottable non-null data. Try selecting numeric Y-axis or another chart type.")

            if len(recs) > 1:
                st.subheader("Additional Auto-Recommended Charts")
                grid_cols = st.columns(2)
                for idx, spec in enumerate(recs[:4]):
                    with grid_cols[idx % 2]:
                        sub_fig = build_plotly_figure(filtered_df, spec, date_cols=filtered_profile.date_cols)
                        if sub_fig is not None:
                            st.plotly_chart(sub_fig, use_container_width=True)

    # ---------------- PAGE 3: ASK YOUR DATA ----------------
    elif page == "Ask Your Data":
        st.subheader("Ask Your Data (Validated Pandas Engine)")
        st.caption(
            "Questions are mapped to deterministic pandas operations on the currently filtered dataset. "
            "Unsupported questions are transparently declined rather than guessed."
        )

        examples = example_questions(filtered_profile)
        st.markdown("**Try an example question:**")
        ex_cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            with ex_cols[i]:
                if st.button(ex, key=f"ex_btn_{i}", use_container_width=True):
                    st.session_state["nl_question"] = ex

        query_text = st.text_input(
            "Ask a question about your filtered data",
            value=st.session_state.get("nl_question", ""),
            placeholder="e.g., Top 5 products by revenue, Average sales, Monthly change, Missing values",
        )
        if query_text:
            st.session_state["nl_question"] = query_text
            res = answer_question(query_text, filtered_df, filtered_profile)
            if res.supported:
                st.success(res.answer)
                st.caption(f"Validated operation: `{res.operation_description}`")
                if res.result_df is not None and not res.result_df.empty:
                    st.dataframe(res.result_df, use_container_width=True, hide_index=True)
            else:
                st.warning(res.answer)
                st.markdown("**Supported question patterns you can try:**")
                for s in res.suggestions:
                    st.markdown(f"- `{s}`")

        st.divider()
        st.subheader("⚡ Ask in Plain English (Groq AI, Beta)")
        st.caption(
            "Optional generative assistant powered by Groq's LLM API. It reasons over a compact "
            "summary of the filtered data above and can handle paraphrased, compound, or open-ended "
            "questions the validated engine declines — but unlike that engine, its answers are "
            "generated text, so verify anything decision-critical with the engine above or the raw data."
        )

        groq_api_key = st.session_state.get("groq_api_key", "").strip() or os.environ.get("GROQ_API_KEY", "")
        groq_model = st.session_state.get("groq_model", DEFAULT_MODEL)

        ai_query = st.text_input(
            "Ask anything about your filtered data in your own words",
            key="groq_query_input",
            placeholder="e.g., Which region should we invest more in next quarter and why?",
        )
        ask_clicked = st.button("Ask Groq", type="primary", disabled=not ai_query.strip())

        if ask_clicked and ai_query.strip():
            if not groq_api_key:
                st.info(
                    "Add a free Groq API key in the sidebar under **⚡ Groq AI Search Settings** "
                    "to enable this assistant (console.groq.com/keys)."
                )
            else:
                with st.spinner(f"Asking {groq_model}..."):
                    context = build_dataset_context(
                        dataset_name=st.session_state["dataset_name"] or "Dataset",
                        df=filtered_df,
                        profile=filtered_profile,
                        insights=insights,
                        active_filters=active_filter_notes,
                    )
                    ai_res = ask_groq(ai_query, context=context, api_key=groq_api_key, model=groq_model)
                if ai_res.ok:
                    latency_note = f" • {ai_res.latency_ms:,} ms" if ai_res.latency_ms else ""
                    safe_answer = html_escape(ai_res.answer).replace("\n", "<br/>")
                    st.markdown(
                        f"""
                        <div class="ds-ai-card">
                            <div class="ds-ai-badge">⚡ Groq AI — {html_escape(str(ai_res.model))}{latency_note}</div>
                            {safe_answer}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Generated by an LLM from a summarized data context — not a direct pandas "
                        "computation. Cross-check exact figures with the validated engine above."
                    )
                else:
                    st.error(ai_res.error)

    # ---------------- PAGE 4: DATA PROFILE & PREVIEW ----------------
    elif page == "Data Profile & Preview":
        st.subheader("Data Quality Warnings")
        if filtered_profile.quality_warnings:
            for w in filtered_profile.quality_warnings:
                st.warning(w)
        else:
            st.success("No missing values, duplicates, constant columns, or IQR outliers detected in the active view.")

        st.subheader("Column Profile")
        st.dataframe(filtered_profile.to_summary_dataframe(), use_container_width=True, hide_index=True)

        st.subheader("Filtered Data Preview (First 100 Rows)")
        st.dataframe(filtered_df.head(100), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
