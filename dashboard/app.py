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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp { background: #f4f6f9; color: #1f2d3d; }
    html, body, [class*="css"], .stApp, .stMarkdown, .stText, .stDataFrame, .stTabs {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    .main .block-container { padding-top: 1.0rem; max-width: 1480px; }
    [data-testid="stSidebar"] {
        background: #f8fafc;
        border-right: 1px solid #d9e2ec;
        box-shadow: inset -1px 0 0 rgba(148, 163, 184, 0.2);
    }
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {
        color: #334155 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stTextInput > div > div > input,
    [data-testid="stSidebar"] .stNumberInput > div > div > input {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        color: #1e293b !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background: #e2e8f0 !important;
        color: #0f172a !important;
    }
    .top-shell {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .dashboard-card {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        color: #1f2d3d;
        box-shadow: 0 1px 2px rgba(31,45,61,0.06);
    }
    .dashboard-card .label { color: #52637a; font-size: 0.82rem; margin-bottom: 0.2rem; }
    .dashboard-card .value { font-size: 1.35rem; font-weight: 700; color: #16325c; }
    .small-note { color: #5f6c80; font-size: 0.86rem; }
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
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#1f2d3d"),
        margin=dict(l=30, r=20, t=50, b=30),
        legend=dict(
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(color="#1f2d3d"),
        ),
        xaxis=dict(gridcolor="#e2e8f0", linecolor="#cbd5e1", zerolinecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#e2e8f0", linecolor="#cbd5e1", zerolinecolor="#cbd5e1"),
    )
    return fig


def _source_counts(df: pd.DataFrame) -> pd.Series:
    if "source_dataset" not in df.columns:
        return pd.Series(dtype=int)
    vc = df["source_dataset"].fillna("").astype(str).value_counts()
    vc = vc[~vc.index.str.startswith("fixtures_")]
    vc = vc[vc.index.str.len() > 0]
    return vc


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
    if st.button("Run analysis", type="primary", use_container_width=True):
        if not str(text).strip():
            st.warning("Enter text or upload screenshot first.")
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
        '<div class="top-shell"><strong>Dashboard</strong> · Social Virality & Sentiment'
        '<div class="small-note">Salesforce-style layout: KPI cards, chart tiles, and guided filters.</div></div>',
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
        before_n = len(df)
        df = df[df["source_dataset"].isin(allowed_sources)].copy()
        if len(df) < before_n:
            st.caption(
                f"Filtered deprecated/legacy sources: kept {len(df):,} of {before_n:,} rows based on allowed_source_ids."
            )

    src_counts = _source_counts(df)
    min_rows = 50000
    with st.sidebar:
        st.subheader("Dataset Filters")
        st.caption("Target: 50,000+ rows per source")
        if not src_counts.empty:
            for sid, cnt in src_counts.items():
                mark = "✅" if cnt >= min_rows else "⚠️"
                st.write(f"{mark} {sid}: {int(cnt):,}")
        else:
            st.warning("No non-fixture source rows found.")
        platforms = sorted(df["platform"].dropna().astype(str).unique().tolist())
        pick_platforms = st.multiselect("Platform", platforms, default=platforms)
        sources = sorted(df["source_dataset"].dropna().astype(str).unique().tolist())
        pick_sources = st.multiselect("Source dataset", sources, default=sources)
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

    st.markdown("### Source Volume and Label Mix")
    grp = (
        merged.assign(viral_label=merged["viral"].map({1.0: "Viral", 0.0: "Not Viral"}).fillna("Unknown"))
        .groupby(["source_dataset", "viral_label"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    gcol1, gcol2 = st.columns(2)
    if len(grp):
        fig = px.bar(
            grp,
            x="source_dataset",
            y="count",
            color="viral_label",
            barmode="stack",
            color_discrete_map={"Viral": "#4a90e2", "Not Viral": "#9bc2f2", "Unknown": "#b0b8c4"},
            title="Rows by Source (stacked by virality label)",
        )
        with gcol1:
            st.plotly_chart(_styled_chart(fig), use_container_width=True)

    if "engagement_score" in merged.columns:
        fig_box = px.box(
            merged.dropna(subset=["engagement_score"]),
            x="platform",
            y="engagement_score",
            color="platform",
            title="Engagement Score Spread by Platform",
        )
        with gcol2:
            st.plotly_chart(_styled_chart(fig_box), use_container_width=True)

    gcol3, gcol4 = st.columns(2)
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
            title="Sentiment Label Coverage",
            color="class",
            color_discrete_map={
                "Positive (1)": "#5cb85c",
                "Not Positive (0)": "#f0ad4e",
                "Unlabeled": "#c3c9d1",
            },
        )
        with gcol3:
            st.plotly_chart(_styled_chart(fig2), use_container_width=True)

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
        with gcol4:
            st.plotly_chart(_styled_chart(fig_tree), use_container_width=True)

    st.markdown("### Record Explorer")
    table = merged[[
        "source_dataset", "platform", "subreddit", "viral", "sent_label", "engagement_score", "text"
    ]].copy()
    table["text"] = table["text"].astype(str).str.slice(0, 220)
    st.dataframe(
        table.sort_values(["source_dataset", "platform"]).head(1000),
        use_container_width=True,
        hide_index=True,
        height=360,
    )

    _predict_panel(mv, ms)


if __name__ == "__main__":
    main()
