"""Read all raw JSONL pulls and write a unified Parquet table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def row_to_unified(row: dict) -> dict:
    title = str(row.get("title") or "")
    body = str(row.get("selftext") or row.get("text") or "")
    text = (title + " " + body).strip()
    sub = row.get("subreddit")
    if sub is None:
        sub = ""
    he = row.get("has_engagement")
    if he is None:
        has_engagement = 1
    else:
        has_engagement = int(bool(he))
    sl = row.get("sent_label")
    if sl is None or sl == "":
        sent_label = float("nan")
    else:
        try:
            sent_label = float(sl)
        except (TypeError, ValueError):
            sent_label = float("nan")
    return {
        "id": str(row.get("id", "")),
        "platform": str(row.get("platform", "")).lower(),
        "text": text,
        "created_utc": float(row.get("created_utc", 0)),
        "subreddit": str(sub),
        "score_upvotes": int(row.get("score_upvotes", row.get("score", 0))),
        "num_comments": int(row.get("num_comments", 0)),
        "like_count": int(row.get("like_count", 0)),
        "retweet_count": int(row.get("retweet_count", 0)),
        "reply_count": int(row.get("reply_count", 0)),
        "sentiment_raw": (
            ""
            if row.get("sentiment_raw") is None
            else str(row.get("sentiment_raw") or "")
        ),
        "sent_label": sent_label,
        "has_engagement": has_engagement,
        "source_dataset": str(row.get("source_dataset", "") or ""),
    }


def load_all_raw(
    *,
    include_all_raw: bool = False,
    input_glob: str | None = None,
) -> pd.DataFrame:
    if input_glob:
        paths = sorted(DATA_RAW.glob(input_glob))
    elif include_all_raw:
        paths = sorted(DATA_RAW.glob("*.jsonl"))
    else:
        # Default to scoped Kaggle loader output to avoid stale legacy JSONL contamination.
        paths = [DATA_RAW / "kaggle_merged.jsonl"]
        paths = [p for p in paths if p.exists()]
    if not paths:
        raise FileNotFoundError(
            f"No JSONL files in {DATA_RAW}. "
            "Run `python -m src.load_kaggle_sources` first, or pass --include-all-raw / --input-glob."
        )
    records: list[dict] = []
    for p in paths:
        for row in _read_jsonl(p):
            records.append(row_to_unified(row))
    df = pd.DataFrame.from_records(records)
    df = df.drop_duplicates(subset=["platform", "id"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge raw JSONL into unified.parquet")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_PROCESSED / "unified.parquet",
    )
    parser.add_argument(
        "--include-all-raw",
        action="store_true",
        help="Merge all data/raw/*.jsonl (legacy/debug mode).",
    )
    parser.add_argument(
        "--input-glob",
        type=str,
        default=None,
        help="Optional JSONL glob inside data/raw (e.g. 'kaggle_*.jsonl').",
    )
    args = parser.parse_args()

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_all_raw(include_all_raw=args.include_all_raw, input_glob=args.input_glob)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
