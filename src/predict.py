"""Score arbitrary text with a saved sklearn pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.features import enrich, modeling_feature_columns


def build_single_row(
    text: str,
    *,
    platform: str,
    subreddit: str,
    created_utc: float,
) -> pd.DataFrame:
    plat = platform.lower()
    sub = subreddit.strip() or ("__x__" if plat == "x" else "news")
    return pd.DataFrame(
        [
            {
                "id": "manual",
                "platform": plat,
                "text": text,
                "created_utc": float(created_utc),
                "subreddit": sub if plat == "reddit" else "",
                "score_upvotes": 0,
                "num_comments": 0,
                "like_count": 0,
                "retweet_count": 0,
                "reply_count": 0,
            }
        ]
    )


def predict_proba_sentiment(
    text: str,
    *,
    platform: str,
    subreddit: str,
    created_utc: float,
    pipeline_path: Path,
) -> tuple[float, float]:
    """Return (P(positive sentiment class), VADER compound)."""
    df = build_single_row(
        text, platform=platform, subreddit=subreddit, created_utc=created_utc
    )
    enriched = enrich(df)
    X, _ = modeling_feature_columns(enriched)
    pipe = joblib.load(pipeline_path)
    p = float(pipe.predict_proba(X)[0, 1])
    compound = float(enriched["sent_compound"].iloc[0])
    return p, compound


def predict_proba_viral(
    text: str,
    *,
    platform: str,
    subreddit: str,
    created_utc: float,
    pipeline_path: Path,
) -> tuple[float, float]:
    df = build_single_row(
        text, platform=platform, subreddit=subreddit, created_utc=created_utc
    )
    enriched = enrich(df)
    X, _ = modeling_feature_columns(enriched)
    pipe = joblib.load(pipeline_path)
    p = float(pipe.predict_proba(X)[0, 1])
    sentiment = float(enriched["sent_compound"].iloc[0])
    return p, sentiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict virality for one post")
    parser.add_argument("--text", required=True)
    parser.add_argument("--platform", choices=("reddit", "x"), default="reddit")
    parser.add_argument("--subreddit", default="news")
    parser.add_argument("--created-utc", type=float, default=0.0, help="Unix seconds")
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=MODELS_DIR / "pipeline_rf.joblib",
    )
    args = parser.parse_args()

    p, sent = predict_proba_viral(
        args.text,
        platform=args.platform,
        subreddit=args.subreddit,
        created_utc=args.created_utc,
        pipeline_path=args.pipeline,
    )
    print(f"P(viral)={p:.4f}  VADER compound={sent:.4f}")


if __name__ == "__main__":
    main()
