"""Train binary sentiment classifiers (positive vs not) on rows with sent_label."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURE_COLS,
    CV_SPLITS,
    DATA_PROCESSED,
    MODELS_DIR,
    NUMERIC_FEATURE_COLS,
    RANDOM_STATE,
    SKLEARN_N_JOBS,
    TEST_SIZE,
    TRAIN_MODE,
    MIN_ROWS_PER_SOURCE,
)
from src.features import enrich, modeling_feature_columns
from src.train import _save_eval_artifacts  # reuse RF eval writer


def _validate_source_sizes(df: pd.DataFrame, min_rows: int = MIN_ROWS_PER_SOURCE) -> None:
    if "source_dataset" not in df.columns:
        return
    vc = df["source_dataset"].fillna("").astype(str).value_counts()
    vc = vc[~vc.index.str.startswith("fixtures_")]
    vc = vc[vc.index.str.len() > 0]
    if vc.empty:
        raise SystemExit(
            "No non-fixture source_dataset rows found. Run `python -m src.load_kaggle_sources` "
            "with real Kaggle CSVs first."
        )
    small = vc[vc < min_rows]
    if not small.empty:
        msg = ", ".join(f"{k}={int(v)}" for k, v in small.items())
        raise SystemExit(
            f"Need >= {min_rows} rows per dataset source before sentiment training. Found: {msg}"
        )


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURE_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURE_COLS,
            ),
        ]
    )


def _make_lr() -> Pipeline:
    return Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    solver="saga",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _make_rf() -> Pipeline:
    return Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=SKLEARN_N_JOBS,
                ),
            ),
        ]
    )


def _cv_scores(
    estimator: Pipeline, X: pd.DataFrame, y: np.ndarray, n_splits: int
) -> dict[str, float]:
    n_splits = max(2, min(n_splits, int(pd.Series(y).value_counts().min()), len(y) // 2))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "neg_log_loss": "neg_log_loss",
    }
    out = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=SKLEARN_N_JOBS,
    )
    return {
        "accuracy_mean": float(np.mean(out["test_accuracy"])),
        "accuracy_std": float(np.std(out["test_accuracy"])),
        "f1_mean": float(np.mean(out["test_f1"])),
        "f1_std": float(np.std(out["test_f1"])),
        "neg_log_loss_mean": float(np.mean(out["test_neg_log_loss"])),
        "neg_log_loss_std": float(np.std(out["test_neg_log_loss"])),
    }


def _test_scores(
    estimator: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray
) -> dict[str, float]:
    y_pred = estimator.predict(X_test)
    proba = estimator.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "log_loss": float(log_loss(y_test, proba)),
    }


def _save_rf_importance(pipe: Pipeline, path: Path) -> None:
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    names = prep.get_feature_names_out()
    imp = clf.feature_importances_
    pd.DataFrame({"feature": names, "importance": imp}).sort_values(
        "importance", ascending=False
    ).to_csv(path, index=False)


def load_sentiment_frame(unified_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(unified_path)
    if "sent_label" not in df.columns:
        df["sent_label"] = np.nan
    df["sent_label"] = pd.to_numeric(df["sent_label"], errors="coerce")
    df = df[df["sent_label"].notna()].copy()
    return enrich(df)


def _train_one_split(
    df: pd.DataFrame, label: str
) -> tuple[dict[str, Any], Pipeline, Pipeline, pd.DataFrame, np.ndarray]:
    X, _ = modeling_feature_columns(df)
    y = df["sent_label"].to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError(f"{label}: need both sentiment classes.")

    n_cv = min(CV_SPLITS, int(pd.Series(y).value_counts().min()), max(2, len(y) // 2))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    lr = _make_lr()
    rf = _make_rf()

    lr_cv = _cv_scores(lr, X_train, y_train, n_cv)
    rf_cv = _cv_scores(rf, X_train, y_train, n_cv)

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    result: dict[str, Any] = {
        "label": label,
        "n_samples": int(len(df)),
        "positive_rate": float(np.mean(y)),
        "logistic_regression": {
            "cv": lr_cv,
            "test": _test_scores(lr, X_test, y_test),
        },
        "random_forest": {
            "cv": rf_cv,
            "test": _test_scores(rf, X_test, y_test),
        },
    }
    return result, lr, rf, X_test, y_test


def _train_joint(df: pd.DataFrame) -> dict[str, Any]:
    metrics, lr, rf, X_test, y_test = _train_one_split(df, "sentiment_joint")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr, MODELS_DIR / "pipeline_lr_sentiment.joblib")
    joblib.dump(rf, MODELS_DIR / "pipeline_rf_sentiment.joblib")
    _save_rf_importance(rf, MODELS_DIR / "rf_feature_importance_sentiment.csv")
    _save_eval_artifacts("sentiment", rf, X_test, y_test)
    return metrics


def _train_per_platform(df: pd.DataFrame) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"mode": "per_platform_sentiment", "platforms": {}}
    for plat in sorted(df["platform"].str.lower().unique()):
        sub = df[df["platform"].str.lower() == plat].copy()
        if len(sub) < 6:
            out["platforms"][plat] = {
                "error": "not enough rows for sentiment training",
                "n_samples": len(sub),
            }
            continue
        try:
            m, lr, rf, X_test, y_test = _train_one_split(sub, plat)
            joblib.dump(lr, MODELS_DIR / f"pipeline_lr_sentiment_{plat}.joblib")
            joblib.dump(rf, MODELS_DIR / f"pipeline_rf_sentiment_{plat}.joblib")
            _save_rf_importance(rf, MODELS_DIR / f"rf_feature_importance_sentiment_{plat}.csv")
            _save_eval_artifacts(f"sentiment_{plat}", rf, X_test, y_test)
            out["platforms"][plat] = m
        except ValueError as e:
            out["platforms"][plat] = {"error": str(e), "n_samples": len(sub)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sentiment binary classifiers")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_PROCESSED / "unified.parquet",
    )
    parser.add_argument(
        "--mode",
        choices=("joint", "per_platform"),
        default=TRAIN_MODE,
    )
    args = parser.parse_args()

    df_s = load_sentiment_frame(args.input)
    _validate_source_sizes(df_s)
    if len(df_s) < 6:
        raise SystemExit(
            f"Not enough labeled rows for sentiment training (n={len(df_s)}). "
            "Check sentiment_raw / sent_label from Kaggle loader."
        )
    if df_s["sent_label"].nunique() < 2:
        raise SystemExit("sent_label has a single class; adjust YAML sentiment lists.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "target": "binary_sentiment_positive",
        "n_rows_labeled": int(len(df_s)),
        "n_rows_unified": int(len(pd.read_parquet(args.input))),
    }

    if args.mode == "joint":
        payload["mode"] = "joint"
        payload["metrics"] = _train_joint(df_s)
    else:
        payload.update(_train_per_platform(df_s))

    out_path = MODELS_DIR / "metrics_sentiment.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
