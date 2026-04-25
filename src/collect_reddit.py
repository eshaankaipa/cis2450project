"""Fetch recent/hot posts from configured subreddits via PRAW; write JSONL under data/raw."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import praw
from dotenv import load_dotenv

from src.config import DATA_RAW, REDDIT_LIMIT_PER_SUB, REDDIT_SORT, SUBREDDITS


def _reddit_client() -> praw.Reddit:
    load_dotenv()
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT")
    if not all([client_id, client_secret, user_agent]):
        raise SystemExit(
            "Missing REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, or REDDIT_USER_AGENT in .env"
        )
    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def collect_subreddit(reddit: praw.Reddit, sub: str, sort: str, limit: int) -> list[dict]:
    sr = reddit.subreddit(sub)
    iterator = getattr(sr, sort, sr.hot)(limit=limit)
    rows: list[dict] = []
    for post in iterator:
        rows.append(
            {
                "platform": "reddit",
                "id": post.id,
                "title": post.title or "",
                "selftext": post.selftext or "",
                "created_utc": float(post.created_utc),
                "subreddit": sub,
                "score_upvotes": int(post.score),
                "num_comments": int(post.num_comments),
                "like_count": 0,
                "retweet_count": 0,
                "reply_count": 0,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Reddit posts to data/raw")
    parser.add_argument("--limit-per-sub", type=int, default=REDDIT_LIMIT_PER_SUB)
    parser.add_argument(
        "--sort",
        choices=("hot", "new", "top"),
        default=REDDIT_SORT,
    )
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    reddit = _reddit_client()
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = DATA_RAW / f"reddit_{run_tag}.jsonl"

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sub in SUBREDDITS:
            rows = collect_subreddit(reddit, sub, args.sort, args.limit_per_sub)
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1

    print(f"Wrote {count} Reddit rows to {out_path}")


if __name__ == "__main__":
    main()
