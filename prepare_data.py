#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Callable

import pandas as pd


def reservoir_sample_dict_rows(
    csv_path: Path,
    sample_size: int,
    seed: int,
    progress_every: int = 500_000,
    row_filter: Callable[[dict[str, str]], bool] | None = None,
) -> tuple[list[dict[str, str]], int, int]:
    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    seen = 0
    valid_seen = 0

    with csv_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        for row in reader:
            seen += 1
            if row_filter is not None and not row_filter(row):
                continue

            valid_seen += 1
            if len(sample) < sample_size:
                sample.append(row)
            else:
                replace_at = rng.randint(0, valid_seen - 1)
                if replace_at < sample_size:
                    sample[replace_at] = row

            if seen % progress_every == 0:
                print(f"[{csv_path.name}] processed {seen:,} rows...")

    return sample, seen, valid_seen


def map_twitter_sentiment(raw_value: Any) -> str:
    value = str(raw_value).strip()
    if value == "" or value.lower() in {"nan", "none", "null"}:
        return "unknown"
    canonical = value[:-2] if value.endswith(".0") else value
    direct_map = {
        "0": "negative",
        "1": "positive",
        "2": "neutral",
        "4": "positive",
    }
    if canonical in direct_map:
        return direct_map[canonical]

    try:
        parsed = float(value)
    except ValueError:
        return "unknown"
    if parsed < 2:
        return "negative"
    if parsed > 2:
        return "positive"
    return "neutral"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\x00", " ").strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample source datasets and build processed tables."
    )
    parser.add_argument(
        "--positive",
        default="/Users/eshaankaipa/Downloads/archive (3)/comments_positive.csv",
        help="Path to comments_positive.csv",
    )
    parser.add_argument(
        "--negative",
        default="/Users/eshaankaipa/Downloads/archive (3)/comments_negative.csv",
        help="Path to comments_negative.csv",
    )
    parser.add_argument(
        "--twitter",
        default="/Users/eshaankaipa/Downloads/cisfinalproject/twitter_dataset.csv",
        help="Path to twitter_dataset.csv",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        help="Rows to sample per source dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling",
    )
    parser.add_argument(
        "--output-dir",
        default="/Users/eshaankaipa/Downloads/cisfinalproject/data/processed",
        help="Directory for processed CSV outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    positive_path = Path(args.positive)
    negative_path = Path(args.negative)
    twitter_path = Path(args.twitter)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for required in (positive_path, negative_path, twitter_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing dataset: {required}")

    print("Sampling positive Reddit comments...")
    pos_rows, pos_total, pos_valid = reservoir_sample_dict_rows(
        positive_path,
        args.sample_size,
        args.seed + 1,
        row_filter=lambda row: clean_text(row.get("text", "")) != "",
    )
    print("Sampling negative Reddit comments...")
    neg_rows, neg_total, neg_valid = reservoir_sample_dict_rows(
        negative_path,
        args.sample_size,
        args.seed + 2,
        row_filter=lambda row: clean_text(row.get("text", "")) != "",
    )
    print("Sampling Twitter posts...")
    tw_rows, tw_total, tw_valid = reservoir_sample_dict_rows(
        twitter_path,
        args.sample_size,
        args.seed + 3,
        row_filter=lambda row: (
            clean_text(row.get("tweet", "")) != ""
            and map_twitter_sentiment(row.get("sentiment", "")) != "unknown"
        ),
    )

    if len(pos_rows) < args.sample_size or len(neg_rows) < args.sample_size:
        raise ValueError("Reddit source has fewer rows than requested sample size.")
    if len(tw_rows) < args.sample_size:
        raise ValueError("Twitter source has fewer rows than requested sample size.")

    reddit_records: list[dict[str, Any]] = []
    for row in pos_rows:
        reddit_records.append(
            {
                "platform": "reddit",
                "dataset_source": "comments_positive",
                "post_id": row.get("id", ""),
                "post_text": clean_text(row.get("text", "")),
                "score": float(row.get("score", 0) or 0),
                "ups": float(row.get("ups", 0) or 0),
                "sentiment_label": "positive",
            }
        )
    for row in neg_rows:
        reddit_records.append(
            {
                "platform": "reddit",
                "dataset_source": "comments_negative",
                "post_id": row.get("id", ""),
                "post_text": clean_text(row.get("text", "")),
                "score": float(row.get("score", 0) or 0),
                "ups": float(row.get("ups", 0) or 0),
                "sentiment_label": "negative",
            }
        )

    twitter_records: list[dict[str, Any]] = []
    twitter_label_counts: dict[str, int] = {}
    for index, row in enumerate(tw_rows):
        raw_sentiment = row.get("sentiment", "")
        mapped = map_twitter_sentiment(raw_sentiment)
        twitter_label_counts[mapped] = twitter_label_counts.get(mapped, 0) + 1
        twitter_records.append(
            {
                "platform": "twitter",
                "dataset_source": "twitter_dataset",
                "post_id": str(row.get("", index)),
                "post_text": clean_text(row.get("tweet", "")),
                "sentiment_raw": raw_sentiment,
                "sentiment_label": mapped,
            }
        )

    reddit_df = pd.DataFrame(reddit_records)
    twitter_df = pd.DataFrame(twitter_records)

    sentiment_df = pd.concat(
        [
            reddit_df[
                ["platform", "dataset_source", "post_id", "post_text", "sentiment_label"]
            ],
            twitter_df[
                ["platform", "dataset_source", "post_id", "post_text", "sentiment_label"]
            ],
        ],
        ignore_index=True,
    )

    reddit_out = output_dir / "reddit_sampled.csv"
    twitter_out = output_dir / "twitter_sampled.csv"
    sentiment_out = output_dir / "sentiment_training.csv"
    summary_out = output_dir / "data_prep_summary.json"

    reddit_df.to_csv(reddit_out, index=False)
    twitter_df.to_csv(twitter_out, index=False)
    sentiment_df.to_csv(sentiment_out, index=False)

    summary = {
        "sample_size_requested_per_dataset": args.sample_size,
        "source_rows_seen": {
            "comments_positive": pos_total,
            "comments_negative": neg_total,
            "twitter_dataset": tw_total,
        },
        "source_rows_valid_for_sampling": {
            "comments_positive": pos_valid,
            "comments_negative": neg_valid,
            "twitter_dataset": tw_valid,
        },
        "sampled_rows_before_text_filter": {
            "comments_positive": len(pos_rows),
            "comments_negative": len(neg_rows),
            "twitter_dataset": len(tw_rows),
        },
        "rows_after_text_filter": {
            "reddit_total": int(len(reddit_df)),
            "twitter_total": int(len(twitter_df)),
            "sentiment_total": int(len(sentiment_df)),
        },
        "twitter_sentiment_label_distribution": twitter_label_counts,
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote: {reddit_out}")
    print(f"Wrote: {twitter_out}")
    print(f"Wrote: {sentiment_out}")
    print(f"Wrote: {summary_out}")
    print(
        "Prepared rows - "
        f"Reddit: {len(reddit_df):,}, Twitter: {len(twitter_df):,}, "
        f"Sentiment set: {len(sentiment_df):,}"
    )


if __name__ == "__main__":
    main()
