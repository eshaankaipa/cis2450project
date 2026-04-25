"""Engagement score and per-platform viral labels (percentile threshold)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import VIRAL_PERCENTILE


def row_engagement_score(row: pd.Series) -> float:
    plat = str(row["platform"]).lower()
    if plat == "reddit":
        u = max(int(row.get("score_upvotes", 0)), 0)
        c = max(int(row.get("num_comments", 0)), 0)
        return float(np.log1p(u) + np.log1p(c))
    likes = max(int(row.get("like_count", 0)), 0)
    rt = max(int(row.get("retweet_count", 0)), 0)
    rep = max(int(row.get("reply_count", 0)), 0)
    return float(np.log1p(likes) + np.log1p(rt) + np.log1p(rep))


def add_engagement_and_viral(
    df: pd.DataFrame,
    percentile: float = VIRAL_PERCENTILE,
) -> pd.DataFrame:
    out = df.copy()
    out["engagement_score"] = out.apply(row_engagement_score, axis=1)
    out["viral"] = 0
    for plat in out["platform"].unique():
        mask = out["platform"].str.lower() == str(plat).lower()
        if mask.sum() == 0:
            continue
        thresh = float(np.percentile(out.loc[mask, "engagement_score"], percentile))
        viral_mask = mask & (out["engagement_score"] >= thresh)
        out.loc[viral_mask, "viral"] = 1
    return out
