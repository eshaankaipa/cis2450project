"""[Legacy] Hugging Face samples → data/raw/*.jsonl.

Prefer `python -m src.load_kaggle_sources` for CIS 2450 Kaggle-based workflow.

Download public Hugging Face samples into data/raw/*.jsonl (same schema as collect_*.py).

Datasets (CC BY 4.0 on Hub cards — verify before publishing beyond class use):
  - emilpartow/reddit_finance_posts_sp500 — Reddit posts with score, num_comments, text
  - haydenbanz/Tweets_Dataset — tweets with likes/shares (streaming; non-streaming build is broken on Hub)

Sentiment for modeling remains VADER in features.py; these tables supply text + engagement for virality labels.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset

from src.config import DATA_RAW

REDDIT_DS = "emilpartow/reddit_finance_posts_sp500"
TWITTER_DS = "haydenbanz/Tweets_Dataset"


def _tweet_id_str(raw: object) -> str:
    if raw is None:
        return ""
    if isinstance(raw, float):
        return str(int(raw))
    return str(raw)


def _parse_tweet_datetime(val: object) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s:
        return 0.0
    # Hub rows use strings like "12/01/2017 19:52" — try US then EU day/month.
    for fmt in ("%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return float(dt.timestamp())
        except ValueError:
            continue
    return 0.0


def write_reddit_jsonl(out: Path, max_rows: int) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    stream = load_dataset(REDDIT_DS, split="train", streaming=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for row in stream:
            if n >= max_rows:
                break
            rec = {
                "platform": "reddit",
                "id": str(row.get("id") or n),
                "title": str(row.get("title") or ""),
                "selftext": str(row.get("text") or ""),
                "created_utc": float(row.get("created_utc") or 0.0),
                "subreddit": str(row.get("subreddit") or ""),
                "score_upvotes": int(row.get("score") or 0),
                "num_comments": int(row.get("num_comments") or 0),
                "like_count": 0,
                "retweet_count": 0,
                "reply_count": 0,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_twitter_jsonl(
    out: Path,
    max_rows: int,
    *,
    language: str | None,
) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    stream = load_dataset(TWITTER_DS, split="train", streaming=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for row in stream:
            if language:
                lang = str(row.get("language") or "").strip().lower()
                if lang != language.strip().lower():
                    continue
            if n >= max_rows:
                break
            likes = int(row.get("number_of_likes") or 0)
            shares = int(row.get("number_of_shares") or 0)
            rec = {
                "platform": "x",
                "id": _tweet_id_str(row.get("id")),
                "title": "",
                "selftext": str(row.get("content") or ""),
                "created_utc": _parse_tweet_datetime(row.get("date_time")),
                "subreddit": "",
                "score_upvotes": 0,
                "num_comments": 0,
                "like_count": likes,
                "retweet_count": shares,
                "reply_count": 0,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preload HF public datasets into data/raw JSONL for preprocess.py"
    )
    parser.add_argument(
        "--reddit-out",
        type=Path,
        default=DATA_RAW / "hf_reddit_finance.jsonl",
    )
    parser.add_argument(
        "--twitter-out",
        type=Path,
        default=DATA_RAW / "hf_tweets_engagement.jsonl",
    )
    parser.add_argument(
        "--reddit-max-rows",
        type=int,
        default=8000,
        help="Cap rows written from Reddit finance dataset (streaming).",
    )
    parser.add_argument(
        "--twitter-max-rows",
        type=int,
        default=8000,
        help="Cap rows written from tweets engagement dataset (streaming).",
    )
    parser.add_argument(
        "--twitter-lang",
        type=str,
        default="en",
        help="Only keep tweets with this language code (empty = all).",
    )
    parser.add_argument("--skip-reddit", action="store_true")
    parser.add_argument("--skip-twitter", action="store_true")
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    lang = args.twitter_lang.strip() or None

    if not args.skip_reddit:
        nr = write_reddit_jsonl(args.reddit_out, max_rows=args.reddit_max_rows)
        print(f"Reddit: wrote {nr} rows -> {args.reddit_out}")
    if not args.skip_twitter:
        nt = write_twitter_jsonl(
            args.twitter_out,
            max_rows=args.twitter_max_rows,
            language=lang,
        )
        print(f"Twitter: wrote {nt} rows -> {args.twitter_out}")

    print("Next: python -m src.preprocess && python -m src.train")


if __name__ == "__main__":
    main()
