"""Train logistic regression and random forest; CV + test metrics; save joblib artifacts."""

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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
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
    VIRAL_PERCENTILE,
    MIN_ROWS_PER_SOURCE,
)
from src.features import enrich, modeling_feature_columns
from src.labels import add_engagement_and_viral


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


def _cv_scores(estimator: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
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
    df = pd.DataFrame({"feature": names, "importance": imp}).sort_values(
        "importance", ascending=False
    )
    df.to_csv(path, index=False)


def _train_one_split(
    df: pd.DataFrame, label: str
) -> tuple[dict[str, Any], Pipeline, Pipeline, pd.DataFrame, np.ndarray]:
    X, _ = modeling_feature_columns(df)
    y = df["viral"].to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError(f"{label}: need both viral classes; check data size and percentile.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    lr = _make_lr()
    rf = _make_rf()

    lr_cv = _cv_scores(lr, X_train, y_train)
    rf_cv = _cv_scores(rf, X_train, y_train)

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    result: dict[str, Any] = {
        "label": label,
        "n_samples": int(len(df)),
        "viral_rate": float(df["viral"].mean()),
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
    metrics, lr, rf, X_test, y_test = _train_one_split(df, "joint")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr, MODELS_DIR / "pipeline_lr.joblib")
    joblib.dump(rf, MODELS_DIR / "pipeline_rf.joblib")
    _save_rf_importance(rf, MODELS_DIR / "rf_feature_importance.csv")
    _save_eval_artifacts("viral", rf, X_test, y_test)
    return metrics


def _train_per_platform(df: pd.DataFrame) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"mode": "per_platform", "platforms": {}}
    for plat in sorted(df["platform"].str.lower().unique()):
        sub = df[df["platform"].str.lower() == plat].copy()
        if len(sub) < CV_SPLITS * 4:
            out["platforms"][plat] = {
                "error": "not enough rows for stable CV",
                "n_samples": len(sub),
            }
            continue
        try:
            m, lr, rf, X_test, y_test = _train_one_split(sub, plat)
            joblib.dump(lr, MODELS_DIR / f"pipeline_lr_{plat}.joblib")
            joblib.dump(rf, MODELS_DIR / f"pipeline_rf_{plat}.joblib")
            _save_rf_importance(rf, MODELS_DIR / f"rf_feature_importance_{plat}.csv")
            _save_eval_artifacts(f"viral_{plat}", rf, X_test, y_test)
            out["platforms"][plat] = m
        except ValueError as e:
            out["platforms"][plat] = {"error": str(e), "n_samples": len(sub)}
    return out


def load_labeled_frame(unified_path: Path) -> pd.DataFrame:
    """Enrich; compute viral labels only for rows with has_engagement==1."""
    df = pd.read_parquet(unified_path)
    if "has_engagement" not in df.columns:
        df["has_engagement"] = 1
    df["has_engagement"] = df["has_engagement"].fillna(0).astype(int)
    df = enrich(df)
    mask = df["has_engagement"] == 1
    df["engagement_score"] = np.nan
    df["viral"] = np.nan
    if mask.any():
        sub = df.loc[mask].copy()
        sub = add_engagement_and_viral(sub, percentile=VIRAL_PERCENTILE)
        df.loc[sub.index, "engagement_score"] = sub["engagement_score"]
        df.loc[sub.index, "viral"] = sub["viral"]
    return df


def _viral_training_subset(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["has_engagement"].astype(int) == 1].copy()
    out = out.dropna(subset=["viral"])
    return out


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
            f"Need >= {min_rows} rows per dataset source before training. Found: {msg}"
        )


def _save_eval_artifacts(
    name: str,
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    pd.DataFrame(
        {"y_true": y_test, "y_pred": y_pred, "y_proba": proba}
    ).to_parquet(MODELS_DIR / f"{name}_rf_test_eval.parquet", index=False)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    with (MODELS_DIR / f"{name}_rf_eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "confusion_matrix": cm.tolist(),
                "precision": float(prec),
                "recall": float(rec),
            },
            f,
            indent=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train virality classifiers")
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

    df = load_labeled_frame(args.input)
    _validate_source_sizes(df)
    dfv = _viral_training_subset(df)
    if len(dfv) < CV_SPLITS * 4:
        raise SystemExit(
            f"Not enough rows with engagement for virality training (n={len(dfv)}). "
            "Check Kaggle CSVs and has_engagement mapping."
        )
    if dfv["viral"].nunique() < 2:
        raise SystemExit("Viral label has a single class; adjust data or VIRAL_PERCENTILE.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "viral_percentile": VIRAL_PERCENTILE,
        "engagement_formula": {
            "reddit": "log1p(upvotes) + log1p(comments)",
            "x": "log1p(likes) + log1p(retweets) + log1p(replies)",
        },
        "features_note": "No engagement counts used as predictors; labels only.",
        "n_rows_unified": int(len(df)),
        "n_rows_viral_train": int(len(dfv)),
    }

    if args.mode == "joint":
        payload["mode"] = "joint"
        payload["metrics"] = _train_joint(dfv)
    else:
        payload.update(_train_per_platform(dfv))

    out_metrics = MODELS_DIR / "metrics.json"
    with out_metrics.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote metrics to {out_metrics}")


if __name__ == "__main__":
    main()
