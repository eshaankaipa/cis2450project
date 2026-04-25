"""Sentiment (VADER), text stats, cyclical time encoding — no engagement features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def sentiment_scores(text: str) -> dict[str, float]:
    return _analyzer.polarity_scores(text or "")


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    texts = out["text"].fillna("").astype(str)

    sent = texts.apply(sentiment_scores)
    out["sent_neg"] = sent.apply(lambda x: x["neg"])
    out["sent_neu"] = sent.apply(lambda x: x["neu"])
    out["sent_pos"] = sent.apply(lambda x: x["pos"])
    out["sent_compound"] = sent.apply(lambda x: x["compound"])

    out["char_len"] = texts.str.len()
    wc = texts.str.split().str.len()
    out["word_count"] = wc.fillna(0).astype(float)
    out["hashtag_count"] = texts.str.count(r"#\w+").fillna(0).astype(float)
    out["has_url"] = texts.str.contains(r"https?://", regex=True, na=False).astype(int)

    ts = pd.to_datetime(out["created_utc"], unit="s", utc=True)
    hour = ts.dt.hour.astype(float)
    dow = ts.dt.dayofweek.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    out["platform_x"] = (out["platform"].str.lower() == "x").astype(int)
    sub = out["subreddit"].fillna("").astype(str).replace("", "__x__")
    out["subreddit_clean"] = sub

    return out


def modeling_feature_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return X with only non-leakage columns for sklearn (numeric + raw categorical for OHE)."""
    from src.config import CATEGORICAL_FEATURE_COLS, NUMERIC_FEATURE_COLS

    cols = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[cols].copy(), cols
