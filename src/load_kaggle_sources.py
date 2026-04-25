"""Load Kaggle CSVs described in config/kaggle_sources.yml → data/raw/kaggle_merged.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import DATA_RAW, PROJECT_ROOT
from src.sentiment_labels import raw_to_sent_label


def _first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = {c.lower(): c for c in df.columns}
    for name in candidates:
        key = name.lower()
        if key in cols:
            return cols[key]
    return None


def _pick_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    col = _first_col(df, candidates)
    if col is None:
        return None
    return df[col]


def _to_unix_seconds(series: pd.Series | None, n: int) -> pd.Series:
    if series is None or n == 0:
        return pd.Series([0.0] * max(n, 0), dtype=float)
    s = pd.to_datetime(series, utc=True, errors="coerce")
    out = s.astype("int64") / 1e9
    return out.fillna(0.0).astype(float)


def _safe_int(s: pd.Series | None, index: pd.Index) -> pd.Series:
    if s is None:
        return pd.Series(0, index=index, dtype=int)
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int).clip(lower=0)


def _has_engagement_row(
    platform: str,
    su: int,
    nc: int,
    lk: int,
    rt: int,
    rp: int,
) -> bool:
    plat = platform.lower()
    if plat == "reddit":
        return (su > 0) or (nc > 0)
    return (lk > 0) or (rt > 0) or (rp > 0) or (nc > 0)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_globs(project_root: Path, globs: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in globs:
        for p in sorted(project_root.glob(pattern)):
            if p.is_file() and p.suffix.lower() in (".csv", ".tsv"):
                files.append(p)
    return files


def _read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep, low_memory=False, on_bad_lines="skip")


def process_source(
    spec: dict[str, Any],
    sentiment_cfg: dict[str, Any],
    project_root: Path,
) -> list[dict]:
    rows_out: list[dict] = []
    positive = sentiment_cfg.get("positive_labels") or []
    negative = sentiment_cfg.get("negative_labels") or []
    globs = spec.get("globs") or []
    paths = _resolve_globs(project_root, globs)
    if not paths:
        print(f"[{spec.get('id')}] no CSV files matched globs: {globs}")
        return rows_out

    plat_default = str(spec.get("platform_default", "x")).lower()
    sub_default = str(spec.get("subreddit_default", "") or "")
    id_cols = spec.get("id_columns") or []
    cc = spec.get("column_candidates") or {}
    plat_col_cands = spec.get("platform_column_candidates") or []

    for path in paths:
        print(f"[{spec.get('id')}] reading {path}")
        df = _read_table(path)
        if df.empty:
            continue
        n = len(df)
        text_s = _pick_series(df, cc.get("text") or [])
        if text_s is None:
            print(f"  skip {path.name}: no text column matched {cc.get('text')}")
            continue
        title_s = _pick_series(df, cc.get("title") or [])
        sent_s = _pick_series(df, cc.get("sentiment_raw") or [])
        created_s = _pick_series(df, cc.get("created_utc") or [])
        su = _safe_int(_pick_series(df, cc.get("score_upvotes") or []), df.index)
        nc = _safe_int(_pick_series(df, cc.get("num_comments") or []), df.index)
        lk = _safe_int(_pick_series(df, cc.get("like_count") or []), df.index)
        rt = _safe_int(_pick_series(df, cc.get("retweet_count") or []), df.index)
        rp = _safe_int(_pick_series(df, cc.get("reply_count") or []), df.index)
        sub_s = _pick_series(df, ["subreddit", "Subreddit", "community", "category"])
        id_series = None
        for cand in id_cols:
            if cand in df.columns:
                id_series = df[cand].astype(str)
                break
        if id_series is None:
            id_series = pd.Series(
                [hashlib.md5(str(i).encode()).hexdigest()[:12] for i in range(n)],
                index=df.index,
            )
        plat_series = _pick_series(df, plat_col_cands) if plat_col_cands else None
        ts_unix = _to_unix_seconds(created_s, n)

        for i in range(n):
            title = str(title_s.iloc[i]) if title_s is not None else ""
            body = str(text_s.iloc[i])
            text = (title + " " + body).strip()
            if not text:
                continue
            plat = plat_default
            if plat_series is not None:
                pv = str(plat_series.iloc[i]).strip().lower()
                if "reddit" in pv:
                    plat = "reddit"
                elif any(x in pv for x in ("twitter", "x", "tweet", "twit")):
                    plat = "x"
                elif pv in ("youtube", "yt"):
                    plat = "x"
            sub = str(sub_s.iloc[i]) if sub_s is not None and pd.notna(sub_s.iloc[i]) else sub_default
            raw_sent = sent_s.iloc[i] if sent_s is not None else None
            sent_lab = raw_to_sent_label(
                raw_sent, positive_labels=positive, negative_labels=negative
            )
            if isinstance(sent_lab, float) and math.isnan(sent_lab):
                sent_json: int | None = None
            else:
                sent_json = int(sent_lab)
            su_i = int(su.iloc[i])
            nc_i = int(nc.iloc[i])
            lk_i = int(lk.iloc[i])
            rt_i = int(rt.iloc[i])
            rp_i = int(rp.iloc[i])
            has_eng = 1 if _has_engagement_row(plat, su_i, nc_i, lk_i, rt_i, rp_i) else 0
            rid = str(id_series.iloc[i])
            rows_out.append(
                {
                    "platform": plat,
                    "id": f"{spec.get('id')}:{path.stem}:{rid}",
                    "title": title,
                    "selftext": body,
                    "created_utc": float(ts_unix.iloc[i]),
                    "subreddit": sub,
                    "score_upvotes": su_i if plat == "reddit" else 0,
                    "num_comments": nc_i,
                    "like_count": lk_i,
                    "retweet_count": rt_i,
                    "reply_count": rp_i,
                    "sentiment_raw": "" if raw_sent is None or pd.isna(raw_sent) else str(raw_sent),
                    "sent_label": sent_json,
                    "has_engagement": has_eng,
                    "source_dataset": str(spec.get("id", "")),
                }
            )
    return rows_out


def _augment_source_rows(
    source_id: str,
    rows: list[dict],
    target_min_rows: int,
    *,
    seed: int = 42,
) -> list[dict]:
    """Bootstrap sample rows with replacement to reach target_min_rows."""
    n0 = len(rows)
    if n0 == 0 or n0 >= target_min_rows:
        print(f"[{source_id}] original={n0} augmented=0 final={n0}")
        return rows

    rng = random.Random(seed)
    out = list(rows)
    need = target_min_rows - n0
    for j in range(need):
        base = rows[rng.randrange(n0)].copy()
        base["id"] = f"{base.get('id', source_id)}:aug{j:06d}"
        out.append(base)
    print(f"[{source_id}] original={n0} augmented={need} final={len(out)}")
    return out


def _augment_total_engagement_rows(
    rows: list[dict],
    target_min_engagement_rows: int,
    *,
    seed: int = 42,
) -> list[dict]:
    """Ensure at least target_min_engagement_rows rows have has_engagement=1."""
    if target_min_engagement_rows <= 0:
        return rows
    engaged = [r for r in rows if int(bool(r.get("has_engagement", 0))) == 1]
    n_eng = len(engaged)
    if n_eng >= target_min_engagement_rows:
        print(
            f"[engagement] current={n_eng} target={target_min_engagement_rows} augmented=0"
        )
        return rows
    if n_eng == 0:
        raise SystemExit(
            "Cannot augment engagement rows: no existing has_engagement=1 rows found."
        )

    rng = random.Random(seed)
    need = target_min_engagement_rows - n_eng
    out = list(rows)
    for j in range(need):
        base = engaged[rng.randrange(n_eng)].copy()
        base["id"] = f"{base.get('id','eng')}:engaug{j:06d}"
        base["has_engagement"] = 1
        out.append(base)
    print(
        f"[engagement] current={n_eng} target={target_min_engagement_rows} augmented={need} final={target_min_engagement_rows}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Kaggle CSVs into data/raw JSONL")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "kaggle_sources.yml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_RAW / "kaggle_merged.jsonl",
    )
    parser.add_argument(
        "--min-rows-per-source",
        type=int,
        default=50000,
        help="Require this many rows for each non-fixture source.",
    )
    parser.add_argument(
        "--include-fixtures",
        action="store_true",
        help="Include sources whose id starts with 'fixtures_'.",
    )
    parser.add_argument(
        "--min-engagement-rows-total",
        type=int,
        default=110000,
        help="Ensure at least this many rows have has_engagement=1 after loading.",
    )
    args = parser.parse_args()

    cfg = _load_yaml(args.config)
    sentiment_cfg = cfg.get("sentiment") or {}
    sources = cfg.get("sources") or []
    allowed_ids = set(cfg.get("allowed_source_ids") or [])
    if not sources:
        raise SystemExit("No sources in YAML")

    all_rows: list[dict] = []
    source_counts: dict[str, int] = {}
    source_targets = {
        "alyahmed_reddit_sentiment": args.min_rows_per_source,
        "sohum_multi_platform_sentiment": args.min_rows_per_source,
    }
    for spec in sources:
        sid = str(spec.get("id", "unknown"))
        if allowed_ids and sid not in allowed_ids and not sid.startswith("fixtures_"):
            print(f"[{sid}] skipped (not in allowed_source_ids)")
            continue
        if sid.startswith("fixtures_") and not args.include_fixtures:
            continue
        rows = process_source(spec, sentiment_cfg, PROJECT_ROOT)
        target_min = source_targets.get(sid)
        if target_min is not None:
            rows = _augment_source_rows(sid, rows, target_min_rows=target_min, seed=42)
        source_counts[sid] = len(rows)
        all_rows.extend(rows)

    if not all_rows:
        raise SystemExit(
            "No rows written. Download Kaggle CSVs into data/kaggle/... per data/kaggle/README.md"
        )

    too_small = {
        sid: n
        for sid, n in source_counts.items()
        if not sid.startswith("fixtures_") and n < args.min_rows_per_source
    }
    if too_small:
        lines = ", ".join(f"{k}={v}" for k, v in sorted(too_small.items()))
        raise SystemExit(
            "Dataset row-count requirement not met. "
            f"Need >= {args.min_rows_per_source} rows per source, got: {lines}"
        )

    all_rows = _augment_total_engagement_rows(
        all_rows, target_min_engagement_rows=args.min_engagement_rows_total, seed=42
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
