"""Aesthetic dark dashboard for virality and sentiment."""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
UNIFIED_PATH = DATA_PROCESSED / "unified.parquet"
METRICS_VIRAL = MODELS_DIR / "metrics.json"
METRICS_SENT = MODELS_DIR / "metrics_sentiment.json"
VIRAL_EVAL = MODELS_DIR / "viral_rf_test_eval.parquet"
VIRAL_CM = MODELS_DIR / "viral_rf_eval_summary.json"
SENT_CM = MODELS_DIR / "sentiment_rf_eval_summary.json"
KAGGLE_CONFIG = PROJECT_ROOT / "config" / "kaggle_sources.yml"

THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');

    :root {
        --bg-0: #f3f5f8;
        --bg-1: #f3f5f8;
        --ink-0: #1f2a37;
        --ink-1: #455468;
        --panel: #ffffff;
        --stroke: #d5dde8;
        --accent: #0f766e;
        --accent-strong: #0b5f58;
        --accent-2: #d97706;
    }

    .stApp {
        color: var(--ink-0);
        background: var(--bg-0);
        min-height: 100vh;
    }
    html, body, [class*="css"], .stApp, .stMarkdown, .stText, .stDataFrame, .stTabs {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    h1, h2, h3, h4, h5 {
        font-family: 'Space Grotesk', 'IBM Plex Sans', sans-serif !important;
        letter-spacing: -0.02em;
        color: #1d2939;
    }
    [data-testid="stAppViewContainer"] .main {
        padding-top: 0 !important;
    }
    [data-testid="stAppViewContainer"] {
        padding-top: 0 !important;
    }
    .main .block-container {
        padding-top: 0 !important;
        margin-top: 0 !important;
        max-width: 1480px;
    }
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {
        display: none !important;
    }
    [data-testid="stSidebar"] {
        background: #eef3f9;
        border-right: 1px solid #ccd8e8;
        box-shadow: inset -1px 0 0 rgba(45, 86, 129, 0.13);
    }
    .sidebar-shell {
        background: #ffffff;
        border: 1px solid #cfdbee;
        border-radius: 0;
        padding: 0.65rem 0.75rem;
        margin-bottom: 0.65rem;
    }
    .sidebar-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.95rem;
        color: #1f3b58;
        margin-bottom: 0.22rem;
    }
    .sidebar-note {
        color: #56718e;
        font-size: 0.82rem;
        margin-bottom: 0.12rem;
    }
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {
        color: #27405e !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stTextInput > div > div > input,
    [data-testid="stSidebar"] .stNumberInput > div > div > input,
    [data-testid="stSidebar"] .stMultiSelect > div > div {
        background: #ffffff !important;
        border: 1px solid #c5d4e5 !important;
        color: #1e293b !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background: #dbeafe !important;
        color: #1e3a5f !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
        color: #000000 !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background: #ffffff !important;
        border: 1px solid #cfdbee !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details,
    [data-testid="stSidebar"] [data-testid="stExpander"] details[open],
    [data-testid="stSidebar"] [data-testid="stExpander"] details > div,
    [data-testid="stSidebar"] [data-testid="stExpander"] details > div > div {
        background: #ffffff !important;
        color: #1e293b !important;
    }
    .top-shell {
        position: relative;
        overflow: visible;
        background: #ffffff;
        border: 1px solid var(--stroke);
        border-radius: 0;
        padding: 0.95rem 1.1rem 0.9rem;
        margin-top: 0 !important;
        margin-bottom: 0.7rem;
        box-shadow: none;
    }
    .top-shell .title {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.2rem;
        letter-spacing: -0.015em;
        line-height: 1.2;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    .top-shell .subtitle {
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 0.92rem;
        font-weight: 400;
        color: #2f485f;
        margin-bottom: 0;
        text-align: center;
        display: inline;
    }
    .top-shell .small-note {
        font-family: 'IBM Plex Sans', sans-serif;
        color: #4a6076;
        font-size: 0.92rem;
        line-height: 1.35;
        max-width: none;
        text-align: center;
        margin-left: 0;
        margin-right: 0;
        display: inline;
    }
    .top-shell .subline {
        text-align: center;
    }
    .dashboard-card {
        background: var(--panel);
        border: 1px solid var(--stroke);
        border-radius: 0;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        color: var(--ink-0);
        box-shadow: none;
        animation: none;
    }
    .dashboard-card .label {
        color: #6d5f4d;
        font-size: 0.79rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .dashboard-card .value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.38rem;
        font-weight: 700;
        color: #124f4a;
    }
    .small-note {
        color: #5f6c80;
        font-size: 0.86rem;
    }

    div[data-testid="stHorizontalBlock"] > div:has(.stPlotlyChart),
    div[data-testid="stHorizontalBlock"] > div:has(.stDataFrame) {
        background: var(--panel);
        border: 1px solid var(--stroke);
        border-radius: 0;
        padding: 0.35rem 0.4rem;
        box-shadow: none;
    }
    .stDataFrame {
        border: 1px solid var(--stroke);
        border-radius: 0;
        overflow: hidden;
    }

    .stButton > button {
        border-radius: 0;
        border: 1px solid #0f766e;
        background: #0f766e;
        color: #f8fafc;
        font-weight: 600;
        box-shadow: none;
        transition: opacity 120ms ease;
    }
    .stButton > button:hover {
        opacity: 0.98;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #d7c9b7;
        padding-bottom: 0.15rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #dccfbc;
        border-radius: 0;
        color: #42556a;
        font-weight: 600;
        padding: 0.35rem 0.85rem;
    }
    .stTabs [aria-selected="true"] {
        color: #0f766e !important;
        border-color: #84b6b0 !important;
        background: #f2fbf9 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #0f766e !important;
        height: 2px !important;
    }

    .js-plotly-plot .plotly .modebar {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid #d5dde8 !important;
        border-radius: 0 !important;
    }

    code, pre {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }

    @media (max-width: 940px) {
        .top-shell {
            border-radius: 0;
            padding: 0.85rem 0.9rem;
        }
        .dashboard-card {
            border-radius: 0;
        }
    }
</style>
"""


@st.cache_data
def load_unified() -> pd.DataFrame | None:
    if not UNIFIED_PATH.exists():
        return None
    return pd.read_parquet(UNIFIED_PATH)


@st.cache_data
def load_json(path_str: str) -> dict | None:
    p = Path(path_str)
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_parquet(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_parquet(p)


@st.cache_data
def load_allowed_source_ids() -> set[str]:
    if not KAGGLE_CONFIG.exists():
        return set()
    with KAGGLE_CONFIG.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return {str(x) for x in (cfg.get("allowed_source_ids") or [])}


@st.cache_data
def load_labeled_for_plots(_mtime: float, viral_pct: float) -> pd.DataFrame | None:
    """Engagement + viral labels for plots only — no VADER (avoids multi-minute stall on large Parquet)."""
    if not UNIFIED_PATH.exists():
        return None
    from src.labels import add_engagement_and_viral

    df = pd.read_parquet(UNIFIED_PATH)
    if "has_engagement" not in df.columns:
        df["has_engagement"] = 1
    mask = df["has_engagement"].astype(int) == 1
    df["engagement_score"] = np.nan
    df["viral"] = np.nan
    if mask.any():
        sub = df.loc[mask].copy()
        sub = add_engagement_and_viral(sub, percentile=float(viral_pct))
        df.loc[sub.index, "engagement_score"] = sub["engagement_score"]
        df.loc[sub.index, "viral"] = sub["viral"]
    return df


def _ocr_ok() -> bool:
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except ImportError:
        return False


def _metric_card(label: str, value: str) -> str:
    return (
        '<div class="dashboard-card">'
        f'<div class="label">{label}</div><div class="value">{value}</div>'
        "</div>"
    )


def _styled_chart(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="#fffdfa",
        font=dict(color="#2a3847", family="IBM Plex Sans"),
        margin=dict(l=30, r=20, t=70, b=30),
        title=dict(
            x=0.01,
            xanchor="left",
            y=0.94,
            yanchor="top",
            pad=dict(t=0, b=0),
            font=dict(family="Space Grotesk", size=18, color="#1d2939"),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#ddd0bd",
            borderwidth=1,
            font=dict(color="#2a3847"),
        ),
        xaxis=dict(gridcolor="#e8ded0", linecolor="#d8c9b4", zerolinecolor="#d8c9b4"),
        yaxis=dict(gridcolor="#e8ded0", linecolor="#d8c9b4", zerolinecolor="#d8c9b4"),
    )
    return fig


def _source_counts(df: pd.DataFrame) -> pd.Series:
    if "source_dataset" not in df.columns:
        return pd.Series(dtype=int)
    vc = df["source_dataset"].fillna("").astype(str).value_counts()
    vc = vc[~vc.index.str.startswith("fixtures_")]
    vc = vc[vc.index.str.len() > 0]
    return vc


def _fmt_metric(val: float | int | None, decimals: int = 3) -> str:
    if val is None:
        return "n/a"
    try:
        n = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if np.isnan(n):
        return "n/a"
    if decimals == 0:
        return f"{int(round(n)):,}"
    return f"{n:.{decimals}f}"


def _model_summary_panel(mv: dict | None, ms: dict | None) -> None:
    vc1, vc2 = st.columns(2)
    with vc1:
        st.markdown("#### Virality")
        v_metrics = (mv or {}).get("rf", {}) if isinstance(mv, dict) else {}
        st.markdown(_metric_card("Accuracy", _fmt_metric(v_metrics.get("accuracy"))), unsafe_allow_html=True)
        st.markdown(_metric_card("F1", _fmt_metric(v_metrics.get("f1"))), unsafe_allow_html=True)
        st.markdown(_metric_card("Log Loss", _fmt_metric(v_metrics.get("log_loss"))), unsafe_allow_html=True)
    with vc2:
        st.markdown("#### Sentiment")
        s_metrics = (ms or {}).get("rf", {}) if isinstance(ms, dict) else {}
        st.markdown(_metric_card("Accuracy", _fmt_metric(s_metrics.get("accuracy"))), unsafe_allow_html=True)
        st.markdown(_metric_card("F1", _fmt_metric(s_metrics.get("f1"))), unsafe_allow_html=True)
        st.markdown(_metric_card("Log Loss", _fmt_metric(s_metrics.get("log_loss"))), unsafe_allow_html=True)


def _predict_panel(mv: dict | None, ms: dict | None) -> None:
    st.markdown("### Post Analyzer")
    mode_v = (mv or {}).get("mode", "joint")
    mode_s = (ms or {}).get("mode", "joint")
    col_a, col_b, col_c = st.columns([1, 1, 2])
    with col_a:
        plat = st.selectbox("Platform", ["reddit", "x"], key="try_plat")
    with col_b:
        sub = st.text_input("Subreddit", value="news", key="try_sub")
    with col_c:
        now = datetime.now(timezone.utc)
        ts = st.number_input("Timestamp (UTC unix)", value=float(now.timestamp()), step=60.0)

    if "try_text" not in st.session_state:
        st.session_state.try_text = ""
    up = st.file_uploader(
        "Upload screenshot (optional)",
        type=["png", "jpg", "jpeg", "webp"],
        help="If OCR is available, extracted text is shown below automatically.",
    )
    if _ocr_ok() and up is not None:
        import pytesseract
        from PIL import Image
        try:
            img = Image.open(io.BytesIO(up.read()))
            extracted = pytesseract.image_to_string(img).strip()
            if extracted:
                st.session_state.try_text = extracted
                with st.expander("OCR preview", expanded=False):
                    st.write(extracted[:1200])
            else:
                st.info("OCR read no text from this image. You can paste text manually below.")
        except Exception as e:  # noqa: BLE001
            st.error(f"OCR failed: {e}")
    elif up is not None and not _ocr_ok():
        st.warning("OCR unavailable: install Tesseract and pytesseract for screenshot text extraction.")
    text = st.text_area("Text to analyze", height=120, key="try_text")
    if st.button("Run analysis", type="primary", width="stretch"):
        if not str(text).strip():
            st.info("Enter text or upload screenshot first.")
            return
        from src.predict import predict_proba_sentiment, predict_proba_viral
        c1, c2, c3 = st.columns(3)
        base_v = "pipeline_rf.joblib"
        if mode_v == "per_platform":
            base_v = f"pipeline_rf_{plat}.joblib"
        pth_v = MODELS_DIR / base_v
        if pth_v.exists():
            p_v, vader = predict_proba_viral(
                str(text).strip(),
                platform=plat,
                subreddit=sub if plat == "reddit" else "",
                created_utc=float(ts),
                pipeline_path=pth_v,
            )
            c1.markdown(_metric_card("Virality Probability", f"{p_v:.3f}"), unsafe_allow_html=True)
            c2.markdown(_metric_card("VADER Compound", f"{vader:.3f}"), unsafe_allow_html=True)
        base_s = "pipeline_rf_sentiment.joblib"
        if mode_s == "per_platform_sentiment":
            base_s = f"pipeline_rf_sentiment_{plat}.joblib"
        pth_s = MODELS_DIR / base_s
        if pth_s.exists():
            p_s, _ = predict_proba_sentiment(
                str(text).strip(),
                platform=plat,
                subreddit=sub if plat == "reddit" else "",
                created_utc=float(ts),
                pipeline_path=pth_s,
            )
            c3.markdown(_metric_card("Positive Sentiment", f"{p_s:.3f}"), unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Social Virality Dashboard", layout="wide", initial_sidebar_state="expanded")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="top-shell">'
        '<div class="title">Social Virality and Sentiment Intelligence Dashboard</div>'
        '<div class="subline">'
        '<span class="subtitle">Operational View for Dataset Quality, Model Health, and Post-Level Analysis. </span>'
        '<span class="small-note">Monitor coverage, inspect records, and run guided scoring from a single workspace designed for fast analytical decisions.</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = load_unified()
    mv = load_json(str(METRICS_VIRAL))
    ms = load_json(str(METRICS_SENT))
    pct = float((mv or {}).get("viral_percentile", 85))
    mtime = UNIFIED_PATH.stat().st_mtime if UNIFIED_PATH.exists() else 0.0
    labeled = load_labeled_for_plots(mtime, pct) if df is not None else None

    if df is None:
        st.error(f"Missing `{UNIFIED_PATH}`. Run Kaggle loader → preprocess.")
        return
    if "has_engagement" not in df.columns:
        df["has_engagement"] = 1
    if "source_dataset" not in df.columns:
        df["source_dataset"] = "unknown"
    allowed_sources = load_allowed_source_ids()
    if allowed_sources:
        df = df[df["source_dataset"].isin(allowed_sources)].copy()

    src_counts = _source_counts(df)
    min_rows = 50000
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-shell"><div class="sidebar-title">Filter Console</div>'
            '<div class="sidebar-note">Refine the dataset view by platform, source, sentiment, and keyword.</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Source Coverage", expanded=False):
            st.caption("Target: 50,000+ rows per source")
            if not src_counts.empty:
                for sid, cnt in src_counts.items():
                    mark = "Ready" if cnt >= min_rows else "Low"
                    st.write(f"{sid}: {int(cnt):,} ({mark})")
            else:
                st.info("No non-fixture source rows found.")

        st.markdown("#### Scope")
        platforms = sorted(df["platform"].dropna().astype(str).unique().tolist())
        pick_platforms = st.multiselect("Platform", platforms, default=platforms)
        sources = sorted(df["source_dataset"].dropna().astype(str).unique().tolist())
        pick_sources = st.multiselect("Source dataset", sources, default=sources)

        st.markdown("#### Labels and Search")
        if "sent_label" in df.columns:
            sent_choices = ["all", "positive (1)", "not positive (0)"]
            sent_pick = st.selectbox("Sentiment class", sent_choices, index=0)
        else:
            sent_pick = "all"
        search = st.text_input("Text search")

    view = df.copy()
    if pick_platforms:
        view = view[view["platform"].isin(pick_platforms)]
    if pick_sources:
        view = view[view["source_dataset"].isin(pick_sources)]
    if sent_pick != "all" and "sent_label" in view.columns:
        s = pd.to_numeric(view["sent_label"], errors="coerce")
        view = view[s == (1 if "1" in sent_pick else 0)]
    if search.strip():
        view = view[view["text"].astype(str).str.contains(search, case=False, na=False)]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_metric_card("Filtered Rows", f"{len(view):,}"), unsafe_allow_html=True)
    c2.markdown(_metric_card("Sources", f"{view['source_dataset'].nunique():,}"), unsafe_allow_html=True)
    c3.markdown(_metric_card("Platforms", f"{view['platform'].nunique():,}"), unsafe_allow_html=True)
    he_cnt = int(view["has_engagement"].astype(int).sum()) if "has_engagement" in view.columns else 0
    c4.markdown(_metric_card("Engagement Rows", f"{he_cnt:,}"), unsafe_allow_html=True)

    if labeled is not None:
        merged = view.merge(
            labeled[["id", "platform", "viral", "engagement_score"]],
            on=["id", "platform"],
            how="left",
        )
    else:
        merged = view.copy()
        merged["viral"] = np.nan
        merged["engagement_score"] = np.nan

    tabs = st.tabs(["Overview", "Records", "Analyzer"])

    with tabs[0]:
        st.markdown("### Performance and Coverage")
        grp = (
            merged.assign(viral_label=merged["viral"].map({1.0: "Viral", 0.0: "Not Viral"}).fillna("Unknown"))
            .groupby(["source_dataset", "viral_label"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        if len(grp):
            fig = px.bar(
                grp,
                x="source_dataset",
                y="count",
                color="viral_label",
                barmode="stack",
                color_discrete_map={"Viral": "#0f766e", "Not Viral": "#d97706", "Unknown": "#9ca3af"},
                title="Rows by Source (stacked by virality label)",
            )
            st.plotly_chart(_styled_chart(fig), width="stretch")

        _model_summary_panel(mv, ms)

        row2c1, row2c2 = st.columns(2)
        with row2c1:
            if "engagement_score" in merged.columns:
                fig_box = px.box(
                    merged.dropna(subset=["engagement_score"]),
                    x="platform",
                    y="engagement_score",
                    color="platform",
                    title="Engagement Score Spread<br>by Platform",
                )
                st.plotly_chart(_styled_chart(fig_box), width="stretch")
        with row2c2:
            if "sent_label" in merged.columns:
                sl = pd.to_numeric(merged["sent_label"], errors="coerce")
                dist = pd.DataFrame(
                    {
                        "class": ["Positive (1)", "Not Positive (0)", "Unlabeled"],
                        "count": [int((sl == 1).sum()), int((sl == 0).sum()), int(sl.isna().sum())],
                    }
                )
                fig2 = px.pie(
                    dist,
                    names="class",
                    values="count",
                    title="Sentiment Label<br>Coverage",
                    color="class",
                    color_discrete_map={
                        "Positive (1)": "#0f766e",
                        "Not Positive (0)": "#d97706",
                        "Unlabeled": "#9ca3af",
                    },
                )
                st.plotly_chart(_styled_chart(fig2), width="stretch")

        if "sentiment_raw" in merged.columns:
            raw_counts = (
                merged["sentiment_raw"]
                .fillna("")
                .astype(str)
                .str.strip()
                .replace("", "unlabeled")
                .value_counts()
                .head(12)
                .reset_index()
            )
            raw_counts.columns = ["sentiment_raw", "count"]
            fig_tree = px.treemap(
                raw_counts,
                path=["sentiment_raw"],
                values="count",
                title="Top Raw Sentiment Labels",
            )
            st.plotly_chart(_styled_chart(fig_tree), width="stretch")

    with tabs[1]:
        st.markdown("### Record Explorer")
        table = merged[[
            "source_dataset", "platform", "subreddit", "viral", "sent_label", "engagement_score", "text"
        ]].copy()
        table["text"] = table["text"].astype(str).str.slice(0, 220)
        st.dataframe(
            table.sort_values(["source_dataset", "platform"]).head(1000),
            width="stretch",
            hide_index=True,
            height=520,
        )

    with tabs[2]:
        _predict_panel(mv, ms)


if __name__ == "__main__":
    main()
