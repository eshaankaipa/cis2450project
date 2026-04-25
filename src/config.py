"""Paths, subreddits, and training hyperparameters."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

SUBREDDITS = ["news", "technology", "funny"]
REDDIT_SORT = "hot"
REDDIT_LIMIT_PER_SUB = 100

# Viral if engagement_score >= this percentile within the same platform (e.g. 85 => top ~15%).
VIRAL_PERCENTILE = float(os.environ.get("VIRAL_PERCENTILE", "85"))

X_SEARCH_QUERY = os.environ.get("X_SEARCH_QUERY", "news -is:retweet lang:en")
X_MAX_RESULTS = int(os.environ.get("X_MAX_RESULTS", "100"))

# joint: one model on Reddit + X stacked; per_platform: separate sklearn pipelines per platform
TRAIN_MODE = os.environ.get("TRAIN_MODE", "joint").lower()

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_SPLITS = 5

# Use 1 in restricted environments; set SKLEARN_N_JOBS=-1 locally for full CPU.
SKLEARN_N_JOBS = int(os.environ.get("SKLEARN_N_JOBS", "1"))
MIN_ROWS_PER_SOURCE = int(os.environ.get("MIN_ROWS_PER_SOURCE", "50000"))

NUMERIC_FEATURE_COLS = [
    "sent_neg",
    "sent_neu",
    "sent_pos",
    "sent_compound",
    "char_len",
    "word_count",
    "hashtag_count",
    "has_url",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "platform_x",
]

CATEGORICAL_FEATURE_COLS = ["subreddit_clean"]
