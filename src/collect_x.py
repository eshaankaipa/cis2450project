"""Fetch recent posts from X API v2 recent search; write JSONL under data/raw."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

from src.config import DATA_RAW, X_MAX_RESULTS, X_SEARCH_QUERY


def _headers() -> dict[str, str]:
    load_dotenv()
    token = os.environ.get("X_BEARER_TOKEN")
    if not token:
        raise SystemExit("Missing X_BEARER_TOKEN in .env")
    return {"Authorization": f"Bearer {token}"}


def _parse_created_utc(iso: str) -> float:
    # X returns e.g. 2024-01-15T12:00:00.000Z
    from datetime import datetime as dt

    if iso.endswith("Z"):
        iso = iso[:-1] + "+00:00"
    return dt.fromisoformat(iso).timestamp()


def fetch_recent_search(query: str, max_results: int) -> list[dict]:
    url = "https://api.x.com/2/tweets/search/recent"
    headers = _headers()
    rows: list[dict] = []
    next_token: str | None = None

    while len(rows) < max_results:
        batch = min(100, max_results - len(rows))
        if batch <= 0:
            break
        params: dict[str, str | int] = {
            "query": query,
            "max_results": batch,
            "tweet.fields": "created_at,public_metrics,text,entities",
        }
        if next_token:
            params["next_token"] = next_token

        resp = requests.get(url, headers=headers, params=params, timeout=60)
        if resp.status_code != 200:
            raise SystemExit(f"X API error {resp.status_code}: {resp.text}")

        payload = resp.json()
        data = payload.get("data") or []
        for t in data:
            pm = t.get("public_metrics") or {}
            created = t.get("created_at") or ""
            rows.append(
                {
                    "platform": "x",
                    "id": t.get("id", ""),
                    "title": "",
                    "selftext": t.get("text") or "",
                    "created_utc": _parse_created_utc(created) if created else 0.0,
                    "subreddit": "",
                    "score_upvotes": 0,
                    "num_comments": int(pm.get("reply_count", 0)),
                    "like_count": int(pm.get("like_count", 0)),
                    "retweet_count": int(pm.get("retweet_count", 0)),
                    "reply_count": int(pm.get("reply_count", 0)),
                }
            )

        meta = payload.get("meta") or {}
        next_token = meta.get("next_token")
        if not next_token:
            break

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect X posts to data/raw")
    parser.add_argument("--query", default=X_SEARCH_QUERY)
    parser.add_argument("--max-results", type=int, default=X_MAX_RESULTS)
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = DATA_RAW / f"x_{run_tag}.jsonl"

    rows = fetch_recent_search(args.query, args.max_results)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} X rows to {out_path}")


if __name__ == "__main__":
    main()
