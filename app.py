#!/usr/bin/env python3
import json
from io import StringIO
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st


DEFAULT_MODELS_DIR = Path("/Users/eshaankaipa/Downloads/cisfinalproject/models")


@st.cache_resource
def load_artifacts(models_dir: Path) -> dict[str, Any]:
    artifacts = {
        "sentiment_vectorizer": joblib.load(models_dir / "sentiment_vectorizer.joblib"),
        "sentiment_model": joblib.load(models_dir / "sentiment_model.joblib"),
        "virality_vectorizer": joblib.load(models_dir / "virality_vectorizer.joblib"),
        "virality_model": joblib.load(models_dir / "virality_model.joblib"),
    }
    metadata_path = models_dir / "model_metadata.json"
    eval_artifacts_path = models_dir / "eval_artifacts.json"
    feature_terms_path = models_dir / "feature_terms.json"
    artifacts["metadata"] = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    artifacts["eval_artifacts"] = (
        json.loads(eval_artifacts_path.read_text(encoding="utf-8"))
        if eval_artifacts_path.exists()
        else {}
    )
    artifacts["feature_terms"] = (
        json.loads(feature_terms_path.read_text(encoding="utf-8"))
        if feature_terms_path.exists()
        else {}
    )
    return artifacts


@st.cache_data
def load_processed_data(project_root: Path) -> dict[str, Any]:
    processed_dir = project_root / "data" / "processed"
    summary_path = processed_dir / "data_prep_summary.json"

    data = {
        "sentiment_training": pd.DataFrame(),
        "reddit_sampled": pd.DataFrame(),
        "twitter_sampled": pd.DataFrame(),
        "virality_training": pd.DataFrame(),
        "prep_summary": {},
    }

    sentiment_path = processed_dir / "sentiment_training.csv"
    reddit_path = processed_dir / "reddit_sampled.csv"
    twitter_path = processed_dir / "twitter_sampled.csv"
    virality_path = processed_dir / "virality_training.csv"

    if sentiment_path.exists():
        data["sentiment_training"] = pd.read_csv(
            sentiment_path, low_memory=False, dtype={"post_id": "string"}
        )
    if reddit_path.exists():
        data["reddit_sampled"] = pd.read_csv(
            reddit_path, low_memory=False, dtype={"post_id": "string"}
        )
    if twitter_path.exists():
        data["twitter_sampled"] = pd.read_csv(
            twitter_path, low_memory=False, dtype={"post_id": "string"}
        )
    if virality_path.exists():
        data["virality_training"] = pd.read_csv(virality_path, low_memory=False)
    if summary_path.exists():
        data["prep_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))

    return data


def ui_preset(presentation_mode: bool) -> dict[str, int | float]:
    if presentation_mode:
        return {
            "text_area_height": 230,
            "chart_small": 340,
            "chart_medium": 430,
            "chart_large": 520,
            "table_small": 300,
            "table_medium": 420,
            "table_large": 650,
            "cm_text_size": 18,
            "axis_label_size": 15,
            "axis_title_size": 17,
            "legend_label_size": 15,
            "legend_title_size": 16,
            "chart_title_size": 22,
        }
    return {
        "text_area_height": 150,
        "chart_small": 260,
        "chart_medium": 320,
        "chart_large": 380,
        "table_small": 220,
        "table_medium": 320,
        "table_large": 470,
        "cm_text_size": 12,
        "axis_label_size": 11,
        "axis_title_size": 13,
        "legend_label_size": 11,
        "legend_title_size": 12,
        "chart_title_size": 16,
    }


def apply_presentation_css(presentation_mode: bool) -> None:
    if not presentation_mode:
        return
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-size: 2.1rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 1.1rem;
        }
        [data-baseweb="tab-list"] button {
            font-size: 1.05rem;
            font-weight: 600;
        }
        .stMarkdown p {
            font-size: 1.03rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_chart(
    chart: alt.Chart | alt.LayerChart | alt.FacetChart | alt.ConcatChart,
    ui: dict[str, int | float],
    *,
    height: int | None = None,
) -> alt.Chart | alt.LayerChart | alt.FacetChart | alt.ConcatChart:
    if height is not None:
        chart = chart.properties(height=height)
    return (
        chart.configure_axis(
            labelFontSize=int(ui["axis_label_size"]),
            titleFontSize=int(ui["axis_title_size"]),
        )
        .configure_legend(
            labelFontSize=int(ui["legend_label_size"]),
            titleFontSize=int(ui["legend_title_size"]),
        )
        .configure_title(
            fontSize=int(ui["chart_title_size"]),
            anchor="start",
        )
        .configure_header(
            labelFontSize=int(ui["axis_label_size"]),
            titleFontSize=int(ui["axis_title_size"]),
        )
    )


def chart_hint(text: str) -> None:
    st.caption(f"How to read: {text}")


def predict_posts(posts_df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    sentiment_vectorizer = artifacts["sentiment_vectorizer"]
    sentiment_model = artifacts["sentiment_model"]
    virality_vectorizer = artifacts["virality_vectorizer"]
    virality_model = artifacts["virality_model"]

    texts = posts_df["post_text"].fillna("").astype(str).tolist()

    s_matrix = sentiment_vectorizer.transform(texts)
    s_probs = sentiment_model.predict_proba(s_matrix)
    s_pred_idx = np.argmax(s_probs, axis=1)
    s_labels = sentiment_model.classes_[s_pred_idx]
    s_conf = np.max(s_probs, axis=1)

    v_matrix = virality_vectorizer.transform(texts)
    v_probs = virality_model.predict_proba(v_matrix)
    # Class order for binary logistic regression can be [0, 1]
    positive_index = int(np.where(virality_model.classes_ == 1)[0][0])
    viral_prob = v_probs[:, positive_index]
    v_label = np.where(viral_prob >= 0.5, "viral", "not_viral")
    v_conf = np.where(viral_prob >= 0.5, viral_prob, 1 - viral_prob)

    output = posts_df.copy()
    output["predicted_sentiment"] = s_labels
    output["sentiment_confidence"] = np.round(s_conf, 4)
    output["predicted_virality"] = v_label
    output["virality_confidence"] = np.round(v_conf, 4)
    output["virality_probability"] = np.round(viral_prob, 4)
    return output


def predict_single_post(text: str, artifacts: dict[str, Any]) -> dict[str, Any]:
    sentiment_vectorizer = artifacts["sentiment_vectorizer"]
    sentiment_model = artifacts["sentiment_model"]
    virality_vectorizer = artifacts["virality_vectorizer"]
    virality_model = artifacts["virality_model"]

    s_vec = sentiment_vectorizer.transform([text])
    s_probs = sentiment_model.predict_proba(s_vec)[0]
    s_idx = int(np.argmax(s_probs))
    s_label = str(sentiment_model.classes_[s_idx])
    s_conf = float(np.max(s_probs))

    v_vec = virality_vectorizer.transform([text])
    v_probs = virality_model.predict_proba(v_vec)[0]
    pos_idx = int(np.where(virality_model.classes_ == 1)[0][0])
    viral_prob = float(v_probs[pos_idx])
    viral_label = "viral" if viral_prob >= 0.5 else "not_viral"
    viral_conf = viral_prob if viral_prob >= 0.5 else 1 - viral_prob

    return {
        "sentiment_label": s_label,
        "sentiment_confidence": s_conf,
        "sentiment_probs": {
            str(label): float(prob)
            for label, prob in zip(sentiment_model.classes_, s_probs, strict=False)
        },
        "virality_label": viral_label,
        "virality_confidence": float(viral_conf),
        "virality_probability": viral_prob,
    }


def parse_uploaded_posts(uploaded_file: Any) -> pd.DataFrame:
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".txt"):
        text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return pd.DataFrame({"post_text": lines})

    if file_name.endswith(".csv"):
        text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        df = pd.read_csv(StringIO(text))
        if "post_text" in df.columns:
            return df[["post_text"]].copy()
        if "tweet" in df.columns:
            df = df.rename(columns={"tweet": "post_text"})
            return df[["post_text"]].copy()
        first_col = df.columns[0]
        return df.rename(columns={first_col: "post_text"})[["post_text"]].copy()

    raise ValueError("Unsupported file type. Upload .txt or .csv")


def curve_dataframe(curve_data: dict[str, Any], x_label: str, y_label: str) -> pd.DataFrame:
    x_values = curve_data.get("x", [])
    y_values = curve_data.get("y", [])
    return pd.DataFrame({x_label: x_values, y_label: y_values})


def confusion_to_df(
    matrix: list[list[int]],
    labels: list[str],
    actual_name: str = "Actual",
    pred_name: str = "Predicted",
    normalize: bool = False,
) -> pd.DataFrame:
    matrix_arr = np.array(matrix, dtype=float)
    if normalize:
        row_sums = matrix_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix_arr = matrix_arr / row_sums

    rows: list[dict[str, Any]] = []
    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            rows.append(
                {
                    actual_name: actual,
                    pred_name: predicted,
                    "Count": float(matrix_arr[i][j]) if normalize else int(matrix_arr[i][j]),
                }
            )
    return pd.DataFrame(rows)


def confusion_chart(
    df: pd.DataFrame,
    actual_name: str,
    pred_name: str,
    title: str,
    ui: dict[str, int | float],
    normalize: bool,
) -> alt.Chart | alt.LayerChart:
    max_val = float(df["Count"].max()) if not df.empty else 0.0
    text_color_cutoff = max_val * 0.5
    base = alt.Chart(df).encode(
        x=alt.X(f"{pred_name}:N", title=pred_name),
        y=alt.Y(f"{actual_name}:N", title=actual_name),
    )
    color_title = "Percent" if normalize else "Count"
    heat = base.mark_rect().encode(color=alt.Color("Count:Q", title=color_title))
    text = base.mark_text(size=int(ui["cm_text_size"])).encode(
        text=alt.Text("Count:Q", format=".1%" if normalize else ".0f"),
        color=alt.condition(alt.datum.Count > text_color_cutoff, alt.value("white"), alt.value("black")),
    )
    return style_chart(
        (heat + text).properties(title=title),
        ui,
        height=int(ui["chart_medium"]),
    )


def section_title(title: str, subtitle: str) -> None:
    st.subheader(title)
    st.caption(subtitle)


def render_single_post_output(
    text: str,
    artifacts: dict[str, Any],
    feature_terms: dict[str, Any],
    ui: dict[str, int | float],
) -> None:
    result = predict_single_post(text, artifacts)
    c1, c2 = st.columns(2)
    c1.metric(
        "Sentiment",
        result["sentiment_label"],
        f"confidence: {result['sentiment_confidence']:.3f}",
    )
    c2.metric(
        "Virality",
        result["virality_label"],
        f"confidence: {result['virality_confidence']:.3f}",
    )
    st.write(f"Virality probability: {result['virality_probability']:.4f}")
    st.progress(min(max(result["virality_probability"], 0.0), 1.0))

    probs_df = pd.DataFrame(
        {
            "label": list(result["sentiment_probs"].keys()),
            "probability": list(result["sentiment_probs"].values()),
        }
    )
    prob_chart = (
        alt.Chart(probs_df)
        .mark_bar()
        .encode(
            x=alt.X("label:N", title="Sentiment label"),
            y=alt.Y("probability:Q", title="Probability"),
            tooltip=["label", alt.Tooltip("probability:Q", format=".3f")],
        )
        .properties(title="Sentiment probability distribution")
    )
    st.altair_chart(
        style_chart(prob_chart, ui, height=int(ui["chart_medium"])),
        use_container_width=True,
    )

    ft_sentiment = feature_terms.get("sentiment", {}).get(result["sentiment_label"], [])
    ft_virality = feature_terms.get("virality", {}).get(
        "viral" if result["virality_label"] == "viral" else "not_viral", []
    )
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("**Top sentiment terms**")
        st.dataframe(
            pd.DataFrame(ft_sentiment[:10]),
            use_container_width=True,
            hide_index=True,
            height=int(ui["table_small"]),
        )
    with a2:
        st.markdown("**Top virality terms**")
        st.dataframe(
            pd.DataFrame(ft_virality[:10]),
            use_container_width=True,
            hide_index=True,
            height=int(ui["table_small"]),
        )


def extract_report_metric(
    report: dict[str, Any], label: str, metric_name: str
) -> float | None:
    section = report.get(label, {})
    value = section.get(metric_name) if isinstance(section, dict) else None
    return float(value) if value is not None else None


def accuracy_from_report(report: dict[str, Any]) -> float | None:
    value = report.get("accuracy")
    return float(value) if value is not None else None


def main() -> None:
    st.set_page_config(page_title="Sentiment + Virality Predictor", layout="wide")
    st.title("Sentiment + Virality Predictor")
    st.caption(
        "Rubric-aligned dashboard for EDA, preprocessing, model assessment, and live prediction."
    )

    models_dir = st.text_input("Models directory", value=str(DEFAULT_MODELS_DIR))
    models_path = Path(models_dir)
    if not models_path.exists():
        st.error(f"Models directory does not exist: {models_path}")
        st.stop()

    try:
        artifacts = load_artifacts(models_path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load model artifacts: {exc}")
        st.stop()

    metadata = artifacts.get("metadata", {})
    eval_artifacts = artifacts.get("eval_artifacts", {})
    feature_terms = artifacts.get("feature_terms", {})
    project_root = models_path.parent
    processed = load_processed_data(project_root)

    sentiment_df = processed.get("sentiment_training", pd.DataFrame())
    reddit_df = processed.get("reddit_sampled", pd.DataFrame())
    twitter_df = processed.get("twitter_sampled", pd.DataFrame())
    virality_df = processed.get("virality_training", pd.DataFrame())
    prep_summary = processed.get("prep_summary", {})

    st.sidebar.header("Dashboard Controls")
    presentation_mode = st.sidebar.toggle(
        "Presentation Mode (bigger UI)",
        value=True,
    )
    ui = ui_preset(presentation_mode)
    apply_presentation_css(presentation_mode)

    platform_options = (
        sorted(sentiment_df["platform"].dropna().astype(str).unique().tolist())
        if not sentiment_df.empty and "platform" in sentiment_df.columns
        else []
    )
    selected_platforms = st.sidebar.multiselect(
        "Platform filter",
        options=platform_options,
        default=platform_options,
    )

    source_options = (
        sorted(sentiment_df["dataset_source"].dropna().astype(str).unique().tolist())
        if not sentiment_df.empty and "dataset_source" in sentiment_df.columns
        else []
    )
    selected_sources = st.sidebar.multiselect(
        "Dataset source filter",
        options=source_options,
        default=source_options,
    )
    sentiment_class_options = (
        sorted(sentiment_df["sentiment_label"].dropna().astype(str).unique().tolist())
        if not sentiment_df.empty and "sentiment_label" in sentiment_df.columns
        else []
    )
    selected_sentiment_classes = st.sidebar.multiselect(
        "Sentiment class filter",
        options=sentiment_class_options,
        default=sentiment_class_options,
    )

    if st.sidebar.button("Reload cached data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.write("Exports")
    st.sidebar.download_button(
        "Download model metadata JSON",
        data=json.dumps(metadata, indent=2).encode("utf-8"),
        file_name="model_metadata.json",
        mime="application/json",
    )
    st.sidebar.download_button(
        "Download eval artifacts JSON",
        data=json.dumps(eval_artifacts, indent=2).encode("utf-8"),
        file_name="eval_artifacts.json",
        mime="application/json",
    )

    counts = metadata.get("dataset_counts", {})
    metrics = metadata.get("metrics", {})
    sentiment_macro_f1 = (
        metrics.get("sentiment_final", {}).get("macro_f1", 0.0) if metrics else 0.0
    )
    virality_accuracy = (
        metrics.get("virality_final", {}).get("overall", {}).get("accuracy", 0.0)
        if metrics
        else 0.0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sentiment rows", f"{int(counts.get('sentiment_training_rows', 0)):,}")
    k2.metric("Virality rows", f"{int(counts.get('virality_training_rows', 0)):,}")
    k3.metric("Sentiment Macro F1", f"{sentiment_macro_f1:.3f}")
    k4.metric("Virality Accuracy", f"{virality_accuracy:.3f}")

    k5, k6, k7 = st.columns(3)
    k5.metric("Virality p-quantile", str(metadata.get("virality_threshold_quantile", "N/A")))
    k6.metric("Virality threshold", str(metadata.get("virality_threshold_value", "N/A")))
    k7.metric("Proxy cutoff", str(metadata.get("proxy_confidence_cutoff", "N/A")))

    tabs = st.tabs(
        ["Predict", "EDA", "Preprocessing", "Model Assessment", "Project Insights"]
    )

    with tabs[0]:
        section_title(
            "Live Prediction",
            "Upload or paste a post to predict sentiment and virality with confidence.",
        )
        chart_hint("Use confidence and probability bars to judge prediction certainty.")
        input_mode = st.radio(
            "Choose input mode",
            options=["Single post", "Upload file (.txt/.csv)"],
            horizontal=True,
            key="predict_mode",
        )

        if input_mode == "Single post":
            user_text = st.text_area(
                "Enter a social media post",
                height=int(ui["text_area_height"]),
                placeholder="Type or paste a post here...",
            )
            if st.button("Predict", key="single_predict_button"):
                if not user_text.strip():
                    st.warning("Please enter some text.")
                    st.stop()

                render_single_post_output(user_text.strip(), artifacts, feature_terms, ui)
        else:
            uploaded = st.file_uploader("Upload .txt or .csv", type=["txt", "csv"])
            if uploaded is None:
                st.info("Upload a file to run batch predictions.")
            else:
                file_name = uploaded.name.lower()
                if file_name.endswith(".txt"):
                    txt_content = uploaded.getvalue().decode("utf-8", errors="ignore").strip()
                    if not txt_content:
                        st.warning("Uploaded .txt file is empty.")
                        st.stop()
                    st.info("Scoring uploaded .txt as a single post (same output as Single post mode).")
                    render_single_post_output(txt_content, artifacts, feature_terms, ui)
                    st.stop()

                try:
                    posts_df = parse_uploaded_posts(uploaded)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not parse uploaded file: {exc}")
                    st.stop()

                posts_df = posts_df[posts_df["post_text"].astype(str).str.len() > 0].copy()
                if len(posts_df) == 0:
                    st.warning("No valid post_text rows found in uploaded file.")
                    st.stop()

                pred_df = predict_posts(posts_df, artifacts)
                st.write(f"Rows scored: {len(pred_df):,}")
                b1, b2 = st.columns(2)
                with b1:
                    dist = (
                        pred_df["predicted_sentiment"]
                        .value_counts()
                        .rename_axis("sentiment")
                        .reset_index(name="count")
                    )
                    chart = (
                        alt.Chart(dist)
                        .mark_bar()
                        .encode(
                            x="sentiment:N",
                            y="count:Q",
                            color="sentiment:N",
                            tooltip=["sentiment", "count"],
                        )
                        .properties(title="Predicted sentiment distribution")
                    )
                    st.altair_chart(
                        style_chart(chart, ui, height=int(ui["chart_medium"])),
                        use_container_width=True,
                    )
                with b2:
                    hist = (
                        alt.Chart(pred_df)
                        .mark_bar()
                        .encode(
                            x=alt.X("virality_probability:Q", bin=alt.Bin(maxbins=30)),
                            y="count()",
                            tooltip=[alt.Tooltip("count():Q", title="count")],
                        )
                        .properties(title="Virality probability histogram")
                    )
                    st.altair_chart(
                        style_chart(hist, ui, height=int(ui["chart_medium"])),
                        use_container_width=True,
                    )

                conf_df = (
                    pred_df.groupby("predicted_sentiment", dropna=False)["sentiment_confidence"]
                    .mean()
                    .reset_index()
                )
                conf_chart = (
                    alt.Chart(conf_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("predicted_sentiment:N", title="Predicted sentiment"),
                        y=alt.Y("sentiment_confidence:Q", title="Avg confidence"),
                        color=alt.Color("predicted_sentiment:N", legend=None),
                        tooltip=[
                            "predicted_sentiment",
                            alt.Tooltip("sentiment_confidence:Q", format=".3f"),
                        ],
                    )
                    .properties(title="Average confidence by predicted sentiment")
                )
                st.altair_chart(
                    style_chart(conf_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

                st.dataframe(
                    pred_df.head(500),
                    use_container_width=True,
                    height=int(ui["table_large"]),
                )
                csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions CSV",
                    data=csv_bytes,
                    file_name="social_media_predictions.csv",
                    mime="text/csv",
                )

    with tabs[1]:
        section_title(
            "EDA",
            "Explore data distributions, sentiment balance, engagement spread, and outliers.",
        )
        if sentiment_df.empty:
            st.warning("Missing processed data. Run prepare_data.py first.")
        else:
            filtered = sentiment_df.copy()
            if selected_platforms:
                filtered = filtered[filtered["platform"].astype(str).isin(selected_platforms)]
            if selected_sources:
                filtered = filtered[filtered["dataset_source"].astype(str).isin(selected_sources)]
            if selected_sentiment_classes:
                filtered = filtered[
                    filtered["sentiment_label"].astype(str).isin(selected_sentiment_classes)
                ]
            filtered = filtered[filtered["post_text"].notna()].copy()
            filtered["text_length"] = filtered["post_text"].astype(str).str.len()

            left, right = st.columns(2)
            with left:
                chart_hint("Longer bars indicate more posts in that text-length range.")
                text_hist = (
                    alt.Chart(filtered)
                    .mark_bar()
                    .encode(
                        x=alt.X("text_length:Q", bin=alt.Bin(maxbins=50), title="Text length"),
                        y=alt.Y("count()", title="Count"),
                        color=alt.Color("platform:N", title="Platform"),
                        tooltip=["platform", alt.Tooltip("count():Q", title="Count")],
                    )
                    .properties(title="Text length distribution by platform")
                )
                st.altair_chart(
                    style_chart(text_hist, ui, height=int(ui["chart_large"])),
                    use_container_width=True,
                )
            with right:
                sentiment_dist = (
                    filtered.groupby(["platform", "sentiment_label"], dropna=False)
                    .size()
                    .reset_index(name="count")
                )
                sentiment_chart = (
                    alt.Chart(sentiment_dist)
                    .mark_bar()
                    .encode(
                        x=alt.X("platform:N", title="Platform"),
                        y=alt.Y("count:Q", title="Count"),
                        color=alt.Color("sentiment_label:N", title="Sentiment label"),
                        tooltip=["platform", "sentiment_label", "count"],
                    )
                    .properties(title="Sentiment class distribution by platform")
                )
                st.altair_chart(
                    style_chart(sentiment_chart, ui, height=int(ui["chart_large"])),
                    use_container_width=True,
                )

            chart_hint("The box shows the middle 50% of text lengths; whiskers show spread.")
            length_box = (
                alt.Chart(filtered)
                .mark_boxplot(extent="min-max")
                .encode(
                    x=alt.X("sentiment_label:N", title="Sentiment class"),
                    y=alt.Y("text_length:Q", title="Text length"),
                    color=alt.Color("sentiment_label:N", legend=None),
                )
                .properties(title="Text-length spread by sentiment class")
            )
            st.altair_chart(
                style_chart(length_box, ui, height=int(ui["chart_medium"])),
                use_container_width=True,
            )

            if not reddit_df.empty:
                reddit_work = reddit_df.copy()
                reddit_work["engagement"] = (
                    np.maximum(
                        np.maximum(reddit_work["score"].fillna(0), reddit_work["ups"].fillna(0)),
                        0,
                    ).astype(float)
                )
                threshold = float(metadata.get("virality_threshold_value", 0))
                use_log_engagement = st.toggle(
                    "Use log-scale engagement axis",
                    value=True,
                    key="eda_log_engagement",
                )
                if use_log_engagement:
                    reddit_work["engagement_plot"] = np.log1p(reddit_work["engagement"])
                    threshold_plot = float(np.log1p(threshold))
                    x_title = "log1p(engagement)"
                    chart_title = "Reddit engagement distribution (log scale)"
                else:
                    reddit_work["engagement_plot"] = reddit_work["engagement"]
                    threshold_plot = threshold
                    x_title = "Engagement"
                    chart_title = "Reddit engagement distribution"

                chart_hint(
                    "The red line is the virality threshold used to label viral vs not_viral."
                )
                engagement_chart = (
                    alt.Chart(reddit_work)
                    .mark_bar()
                    .encode(
                        x=alt.X("engagement_plot:Q", bin=alt.Bin(maxbins=60), title=x_title),
                        y=alt.Y("count()", title="Count"),
                    )
                    .properties(title=chart_title)
                )
                threshold_rule = (
                    alt.Chart(pd.DataFrame({"threshold": [threshold_plot]}))
                    .mark_rule(color="red", strokeWidth=3)
                    .encode(x="threshold:Q")
                )
                st.altair_chart(
                    style_chart(
                        engagement_chart + threshold_rule,
                        ui,
                        height=int(ui["chart_large"]),
                    ),
                    use_container_width=True,
                )

                st.markdown("**High-engagement outliers (top 20 posts)**")
                outliers = (
                    reddit_work.sort_values("engagement", ascending=False)
                    .head(20)[["post_id", "dataset_source", "engagement", "post_text"]]
                )
                st.dataframe(
                    outliers,
                    use_container_width=True,
                    height=int(ui["table_medium"]),
                )

    with tabs[2]:
        section_title(
            "Preprocessing & Feature Engineering",
            "Review sampling funnel, label mapping, proxy-label composition, and feature-space setup.",
        )
        if prep_summary:
            source_rows = prep_summary.get("source_rows_seen", {})
            valid_rows = prep_summary.get("source_rows_valid_for_sampling", {})
            sampled_rows = prep_summary.get("sampled_rows_before_text_filter", {})
            rows_after = prep_summary.get("rows_after_text_filter", {})

            funnel_records: list[dict[str, Any]] = []
            for key in ("comments_positive", "comments_negative", "twitter_dataset"):
                funnel_records.extend(
                    [
                        {"dataset": key, "stage": "seen", "rows": int(source_rows.get(key, 0))},
                        {"dataset": key, "stage": "valid", "rows": int(valid_rows.get(key, 0))},
                        {"dataset": key, "stage": "sampled", "rows": int(sampled_rows.get(key, 0))},
                    ]
                )
            funnel_df = pd.DataFrame(funnel_records)
            chart_hint(
                "Each color is a dataset; compare stage-to-stage drops to see preprocessing impact."
            )
            funnel_chart = (
                alt.Chart(funnel_df)
                .mark_bar()
                .encode(
                    x=alt.X("stage:N", title="Pipeline stage"),
                    y=alt.Y("rows:Q", title="Rows"),
                    color=alt.Color("dataset:N", title="Dataset"),
                    xOffset=alt.XOffset("dataset:N"),
                    tooltip=["dataset", "stage", "rows"],
                )
                .properties(title="Data funnel by dataset")
            )
            st.altair_chart(
                style_chart(funnel_chart, ui, height=int(ui["chart_medium"])),
                use_container_width=True,
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Reddit rows after filtering", f"{int(rows_after.get('reddit_total', 0)):,}")
            c2.metric("Twitter rows after filtering", f"{int(rows_after.get('twitter_total', 0)):,}")
            c3.metric("Sentiment training rows", f"{int(rows_after.get('sentiment_total', 0)):,}")

            twitter_dist = prep_summary.get("twitter_sentiment_label_distribution", {})
            if twitter_dist:
                chart_hint(
                    "This chart highlights class imbalance in Twitter labels (notably small neutral class)."
                )
                twitter_dist_df = pd.DataFrame(
                    {
                        "sentiment_label": list(twitter_dist.keys()),
                        "count": list(twitter_dist.values()),
                    }
                )
                twitter_dist_chart = (
                    alt.Chart(twitter_dist_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("sentiment_label:N", title="Twitter sentiment label"),
                        y=alt.Y("count:Q", title="Count"),
                        color=alt.Color("sentiment_label:N", legend=None),
                        tooltip=["sentiment_label", "count"],
                    )
                    .properties(title="Twitter sampled sentiment-label distribution")
                )
                st.altair_chart(
                    style_chart(twitter_dist_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

        if not twitter_df.empty and "sentiment_raw" in twitter_df.columns:
            st.markdown("**Twitter raw sentiment to mapped sentiment**")
            chart_hint("Shows how raw numeric labels were mapped to final sentiment classes.")
            tw_map = (
                twitter_df.assign(sentiment_raw=twitter_df["sentiment_raw"].astype(str))
                .groupby(["sentiment_raw", "sentiment_label"], dropna=False)
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(20)
            )
            tw_chart = (
                alt.Chart(tw_map)
                .mark_bar()
                .encode(
                    x=alt.X("sentiment_raw:N", title="Raw sentiment value"),
                    y=alt.Y("count:Q", title="Count"),
                    color=alt.Color("sentiment_label:N", title="Mapped label"),
                    tooltip=["sentiment_raw", "sentiment_label", "count"],
                )
                .properties(title="Raw-to-mapped sentiment label summary")
            )
            st.altair_chart(
                style_chart(tw_chart, ui, height=int(ui["chart_medium"])),
                use_container_width=True,
            )

        if not virality_df.empty and "label_source" in virality_df.columns:
            st.markdown("**Virality training label composition**")
            chart_hint(
                "Use this to compare true Reddit labels vs proxy Twitter labels and spot potential label-quality differences."
            )
            virality_comp = (
                virality_df.assign(
                    viral_class=np.where(
                        virality_df["viral_label"].astype(int) == 1, "viral", "not_viral"
                    )
                )
                .groupby(["label_source", "viral_class"], dropna=False)
                .size()
                .reset_index(name="count")
            )
            source_stack_chart = (
                alt.Chart(virality_comp)
                .mark_bar()
                .encode(
                    x=alt.X("label_source:N", title="Label source"),
                    y=alt.Y("count:Q", title="Count"),
                    color=alt.Color("viral_class:N", title="Virality class"),
                    tooltip=["label_source", "viral_class", "count"],
                )
                .properties(title="Virality class composition by label source")
            )
            st.altair_chart(
                style_chart(source_stack_chart, ui, height=int(ui["chart_medium"])),
                use_container_width=True,
            )
            st.info(
                "Caveat: Proxy Twitter labels are model-generated, so they can look cleaner than true-label distributions."
            )

        st.markdown("**Feature-space diagnostics**")
        fs = metadata.get("feature_space", {})
        fs_rows: list[dict[str, Any]] = []
        for name, values in fs.items():
            fs_rows.append(
                {
                    "model": name,
                    "max_features": values.get("max_features"),
                    "ngram_range": values.get("ngram_range"),
                    "min_df": values.get("min_df"),
                    "vocabulary_size": values.get("vocabulary_size"),
                }
            )
        fs_df = pd.DataFrame(fs_rows)
        st.dataframe(
            fs_df,
            use_container_width=True,
            hide_index=True,
            height=int(ui["table_small"]),
        )
        if not fs_df.empty:
            vocab_chart = (
                alt.Chart(fs_df)
                .mark_bar()
                .encode(
                    x=alt.X("model:N", title="Model"),
                    y=alt.Y("vocabulary_size:Q", title="Vocabulary size"),
                    color=alt.Color("model:N", legend=None),
                    tooltip=["model", "vocabulary_size", "ngram_range", "max_features"],
                )
                .properties(title="Vectorizer vocabulary comparison")
            )
            st.altair_chart(
                style_chart(vocab_chart, ui, height=int(ui["chart_small"])),
                use_container_width=True,
            )

    with tabs[3]:
        section_title(
            "Model Assessment & Tuning",
            "Confusion matrices, ROC/PR, calibration, and hyperparameter comparisons.",
        )
        if not eval_artifacts:
            st.warning("Missing eval_artifacts.json. Re-run train_models.py to generate assessment artifacts.")
        else:
            virality_eval = eval_artifacts.get("virality", {})
            sentiment_eval = eval_artifacts.get("sentiment", {})

            normalize_cm = st.toggle(
                "Show normalized confusion matrices",
                value=True,
                key="normalize_confusion_toggle",
            )
            st.markdown("**Confusion Matrices**")
            chart_hint(
                "Rows are true labels and columns are predictions. In normalized mode, each row sums to 100%."
            )
            cm1, cm2 = st.columns(2)
            with cm1:
                sentiment_cm = sentiment_eval.get("overall", {}).get("confusion_matrix", [])
                if sentiment_cm:
                    sentiment_labels = metadata.get("label_sets", {}).get("sentiment_labels", [])
                    cm_df = confusion_to_df(
                        sentiment_cm,
                        sentiment_labels,
                        normalize=normalize_cm,
                    )
                    st.altair_chart(
                        confusion_chart(
                            cm_df,
                            "Actual",
                            "Predicted",
                            "Sentiment confusion matrix",
                            ui,
                            normalize_cm,
                        ),
                        use_container_width=True,
                    )
            with cm2:
                virality_cm = virality_eval.get("overall", {}).get("confusion_matrix", [])
                if virality_cm:
                    cm_df = confusion_to_df(
                        virality_cm,
                        ["not_viral", "viral"],
                        normalize=normalize_cm,
                    )
                    st.altair_chart(
                        confusion_chart(
                            cm_df,
                            "Actual",
                            "Predicted",
                            "Virality confusion matrix",
                            ui,
                            normalize_cm,
                        ),
                        use_container_width=True,
                    )

            by_source = virality_eval.get("by_source", {})
            if by_source:
                st.markdown("**Virality confusion by label source**")
                src_cols = st.columns(max(len(by_source), 1))
                for idx, (source_name, details) in enumerate(by_source.items()):
                    with src_cols[idx]:
                        cm = details.get("confusion_matrix", [])
                        if cm:
                            cm_df = confusion_to_df(
                                cm,
                                ["not_viral", "viral"],
                                normalize=normalize_cm,
                            )
                            st.altair_chart(
                                confusion_chart(
                                    cm_df,
                                    "Actual",
                                    "Predicted",
                                    f"{source_name} confusion",
                                    ui,
                                    normalize_cm,
                                ),
                                use_container_width=True,
                            )

            st.markdown("**Teacher vs final virality model**")
            teacher_report = metrics.get("reddit_teacher", {}).get("classification_report", {})
            teacher_f1 = metrics.get("reddit_teacher", {}).get("f1_binary")
            teacher_acc = accuracy_from_report(teacher_report)
            final_report = virality_eval.get("overall", {}).get("classification_report", {})
            final_f1 = extract_report_metric(final_report, "1", "f1-score")
            final_acc = accuracy_from_report(final_report)
            compare_df = pd.DataFrame(
                [
                    {"model": "Teacher (reddit-only)", "metric": "accuracy", "value": teacher_acc},
                    {"model": "Teacher (reddit-only)", "metric": "f1_viral", "value": teacher_f1},
                    {"model": "Final (hybrid)", "metric": "accuracy", "value": final_acc},
                    {"model": "Final (hybrid)", "metric": "f1_viral", "value": final_f1},
                ]
            ).dropna()
            if not compare_df.empty:
                compare_chart = (
                    alt.Chart(compare_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("metric:N", title="Metric"),
                        y=alt.Y("value:Q", title="Score"),
                        color=alt.Color("model:N", title="Model"),
                        xOffset="model:N",
                        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")],
                    )
                    .properties(title="Virality model comparison")
                )
                st.altair_chart(
                    style_chart(compare_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

            st.markdown("**ROC and Precision-Recall curves (virality)**")
            chart_hint(
                "ROC compares TPR/FPR tradeoff; PR is more informative under class imbalance."
            )
            c1, c2 = st.columns(2)
            with c1:
                roc_df = curve_dataframe(
                    virality_eval.get("overall", {}).get("roc_curve", {}),
                    "False Positive Rate",
                    "True Positive Rate",
                )
                if not roc_df.empty:
                    roc_chart = (
                        alt.Chart(roc_df)
                        .mark_line(strokeWidth=3)
                        .encode(
                            x=alt.X("False Positive Rate:Q"),
                            y=alt.Y("True Positive Rate:Q"),
                        )
                        .properties(title="ROC curve")
                    )
                    roc_baseline = (
                        alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
                        .mark_line(strokeDash=[6, 6], color="gray")
                        .encode(x="x:Q", y="y:Q")
                    )
                    st.altair_chart(
                        style_chart(
                            roc_chart + roc_baseline,
                            ui,
                            height=int(ui["chart_medium"]),
                        ),
                        use_container_width=True,
                    )
            with c2:
                pr_df = curve_dataframe(
                    virality_eval.get("overall", {}).get("pr_curve", {}),
                    "Recall",
                    "Precision",
                )
                if not pr_df.empty:
                    cm_raw = virality_eval.get("overall", {}).get("confusion_matrix", [])
                    prevalence = None
                    if cm_raw and len(cm_raw) == 2 and len(cm_raw[0]) == 2:
                        total = float(np.sum(np.array(cm_raw)))
                        positives = float(cm_raw[1][0] + cm_raw[1][1])
                        prevalence = positives / total if total > 0 else None
                    pr_chart = (
                        alt.Chart(pr_df)
                        .mark_line(strokeWidth=3)
                        .encode(x=alt.X("Recall:Q"), y=alt.Y("Precision:Q"))
                        .properties(title="Precision-Recall curve")
                    )
                    if prevalence is not None:
                        baseline_df = pd.DataFrame(
                            {"x": [0.0, 1.0], "y": [prevalence, prevalence]}
                        )
                        pr_baseline = (
                            alt.Chart(baseline_df)
                            .mark_line(strokeDash=[6, 6], color="gray")
                            .encode(x="x:Q", y="y:Q")
                        )
                        combined = pr_chart + pr_baseline
                    else:
                        combined = pr_chart
                    st.altair_chart(
                        style_chart(combined, ui, height=int(ui["chart_medium"])),
                        use_container_width=True,
                    )

            st.markdown("**Class-level precision/recall/F1**")
            s_metrics = sentiment_eval.get("overall", {}).get("class_metrics", [])
            v_metrics = virality_eval.get("overall", {}).get("class_metrics", [])
            class_df = pd.DataFrame(
                [
                    {"task": "sentiment", **row}
                    for row in s_metrics
                ]
                + [{"task": "virality", **row} for row in v_metrics]
            )
            if not class_df.empty:
                metrics_long = class_df.melt(
                    id_vars=["task", "label"],
                    value_vars=["precision", "recall", "f1"],
                    var_name="metric",
                    value_name="value",
                )
                metric_chart = (
                    alt.Chart(metrics_long)
                    .mark_bar()
                    .encode(
                        x=alt.X("label:N", title="Class"),
                        y=alt.Y("value:Q", title="Score"),
                        color=alt.Color("metric:N", title="Metric"),
                        column=alt.Column("task:N", title="Task"),
                    )
                    .properties(title="Per-class metric comparison")
                )
                st.altair_chart(
                    style_chart(metric_chart, ui, height=int(ui["chart_medium"])),
                    use_container_width=True,
                )

            by_source_rows: list[dict[str, Any]] = []
            for source_name, details in by_source.items():
                report = details.get("classification_report", {})
                accuracy = accuracy_from_report(report)
                f1_viral = extract_report_metric(report, "1", "f1-score")
                precision_viral = extract_report_metric(report, "1", "precision")
                recall_viral = extract_report_metric(report, "1", "recall")
                by_source_rows.extend(
                    [
                        {"source": source_name, "metric": "accuracy", "value": accuracy},
                        {"source": source_name, "metric": "f1_viral", "value": f1_viral},
                        {"source": source_name, "metric": "precision_viral", "value": precision_viral},
                        {"source": source_name, "metric": "recall_viral", "value": recall_viral},
                    ]
                )
            by_source_df = pd.DataFrame(by_source_rows).dropna()
            if not by_source_df.empty:
                chart_hint(
                    "Comparing true_reddit vs proxy_twitter can reveal proxy-label optimism."
                )
                source_metric_chart = (
                    alt.Chart(by_source_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("metric:N", title="Metric"),
                        y=alt.Y("value:Q", title="Score"),
                        color=alt.Color("source:N", title="Source"),
                        xOffset="source:N",
                        tooltip=["source", "metric", alt.Tooltip("value:Q", format=".3f")],
                    )
                    .properties(title="Virality performance by label source")
                )
                st.altair_chart(
                    style_chart(source_metric_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

            st.markdown("**Hyperparameter trial comparison**")
            chart_hint("Higher bars indicate better trial performance for that metric.")
            virality_trials = pd.DataFrame(virality_eval.get("hyperparameter_trials", []))
            if not virality_trials.empty:
                virality_trials["config"] = (
                    "C="
                    + virality_trials["c"].astype(str)
                    + ", ngram="
                    + virality_trials["ngram_range"].astype(str)
                )
                chart = (
                    alt.Chart(virality_trials)
                    .mark_bar()
                    .encode(
                        x=alt.X("score_value:Q", title="F1 binary"),
                        y=alt.Y("config:N", sort="-x", title="Configuration"),
                        tooltip=["max_features", "ngram_range", "c", "score_value"],
                    )
                    .properties(title="Virality tuning trials")
                )
                st.altair_chart(
                    style_chart(chart, ui, height=int(ui["chart_medium"])),
                    use_container_width=True,
                )
            sentiment_trials = pd.DataFrame(sentiment_eval.get("hyperparameter_trials", []))
            if not sentiment_trials.empty:
                sentiment_trials["config"] = (
                    "C="
                    + sentiment_trials["c"].astype(str)
                    + ", ngram="
                    + sentiment_trials["ngram_range"].astype(str)
                )
                chart = (
                    alt.Chart(sentiment_trials)
                    .mark_bar()
                    .encode(
                        x=alt.X("score_value:Q", title="F1 macro"),
                        y=alt.Y("config:N", sort="-x", title="Configuration"),
                        tooltip=["max_features", "ngram_range", "c", "score_value"],
                    )
                    .properties(title="Sentiment tuning trials")
                )
                st.altair_chart(
                    style_chart(chart, ui, height=int(ui["chart_medium"])),
                    use_container_width=True,
                )

            st.markdown("**Virality calibration**")
            chart_hint("Points near the dashed diagonal indicate well-calibrated probabilities.")
            calib = pd.DataFrame(virality_eval.get("overall", {}).get("calibration_bins", []))
            if not calib.empty:
                calibration_chart = (
                    alt.Chart(calib)
                    .mark_line(point=True, strokeWidth=3)
                    .encode(
                        x=alt.X("mean_pred:Q", title="Mean predicted probability"),
                        y=alt.Y("empirical_rate:Q", title="Observed positive rate"),
                        tooltip=["bin_low", "bin_high", "count", "mean_pred", "empirical_rate"],
                    )
                    .properties(title="Calibration curve")
                )
                perfect_line = (
                    alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
                    .mark_line(strokeDash=[5, 5], color="gray")
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    style_chart(
                        calibration_chart + perfect_line,
                        ui,
                        height=int(ui["chart_medium"]),
                    ),
                    use_container_width=True,
                )
                bin_chart = (
                    alt.Chart(calib)
                    .mark_bar()
                    .encode(
                        x=alt.X("bin_index:O", title="Calibration bin"),
                        y=alt.Y("count:Q", title="Posts in bin"),
                        tooltip=["bin_low", "bin_high", "count"],
                    )
                    .properties(title="Calibration bin sample sizes")
                )
                st.altair_chart(
                    style_chart(bin_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

            prob_summary = sentiment_eval.get("class_probability_summary", {})
            if prob_summary:
                chart_hint(
                    "This shows average predicted probability mass assigned to each sentiment class on holdout data."
                )
                prob_df = pd.DataFrame(
                    {
                        "sentiment_label": list(prob_summary.keys()),
                        "mean_probability": list(prob_summary.values()),
                    }
                )
                prob_chart = (
                    alt.Chart(prob_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("sentiment_label:N", title="Sentiment class"),
                        y=alt.Y("mean_probability:Q", title="Mean predicted probability"),
                        color=alt.Color("sentiment_label:N", legend=None),
                        tooltip=["sentiment_label", alt.Tooltip("mean_probability:Q", format=".4f")],
                    )
                    .properties(title="Sentiment class probability summary")
                )
                st.altair_chart(
                    style_chart(prob_chart, ui, height=int(ui["chart_small"])),
                    use_container_width=True,
                )

    with tabs[4]:
        section_title(
            "Project Insights",
            "Interpretation and rubric-focused summary for presentation readiness.",
        )
        st.markdown(
            """
            **What worked well**
            - Reproducible 50k-per-source sampling with clear preprocessing funnel.
            - Unified sentiment modeling across Reddit and Twitter.
            - End-to-end deployment with single and batch prediction UX.

            **Key limitations**
            - Twitter virality uses pseudo labels (not true engagement labels), which can inflate source-specific metrics.
            - Virality minority class is harder to detect than majority class.
            - Neutral sentiment remains underrepresented and harder to classify.

            **Next improvements**
            - Add richer representations (transformer embeddings) and compare with TF-IDF baselines.
            - Add stronger class-balancing or threshold tuning for virality recall.
            - Include richer non-text features when available (timing, hashtags, links, media).
            """
        )

        st.markdown("**Rubric coverage checklist**")
        coverage = pd.DataFrame(
            [
                {"section": "EDA", "status": "Covered", "evidence": "Distributions, outliers, class breakdown"},
                {"section": "Preprocessing", "status": "Covered", "evidence": "Funnel, mapping, proxy composition"},
                {"section": "Model Assessment", "status": "Covered", "evidence": "CM, ROC/PR, calibration, tuning"},
                {"section": "Dashboard Quality", "status": "Covered", "evidence": "Tabs, filters, KPI cards, exports"},
                {"section": "Presentation Readiness", "status": "Covered", "evidence": "Narrative insights + interpretable visuals"},
            ]
        )
        st.dataframe(
            coverage,
            use_container_width=True,
            hide_index=True,
            height=int(ui["table_small"]),
        )

    with st.expander("Raw metadata"):
        st.json(metadata)


if __name__ == "__main__":
    main()
