#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import train_test_split


def to_text_array(series: pd.Series) -> np.ndarray:
    return series.fillna("").astype(str).to_numpy(dtype=object)


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str] | None = None,
) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=label_names if label_names else None,
        output_dict=True,
        zero_division=0,
    )
    return report


def downsample_curve(
    x_values: np.ndarray, y_values: np.ndarray, max_points: int = 300
) -> dict[str, list[float]]:
    if len(x_values) <= max_points:
        return {"x": x_values.tolist(), "y": y_values.tolist()}

    indices = np.linspace(0, len(x_values) - 1, max_points, dtype=int)
    return {"x": x_values[indices].tolist(), "y": y_values[indices].tolist()}


def calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, num_bins: int = 10
) -> list[dict[str, float | int]]:
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bucket_ids = np.digitize(y_prob, bins) - 1
    results: list[dict[str, float | int]] = []
    for idx in range(num_bins):
        mask = bucket_ids == idx
        low = float(bins[idx])
        high = float(bins[idx + 1])
        if not np.any(mask):
            results.append(
                {
                    "bin_index": idx,
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "mean_pred": float((low + high) / 2),
                    "empirical_rate": 0.0,
                }
            )
            continue
        mean_pred = float(np.mean(y_prob[mask]))
        empirical_rate = float(np.mean(y_true[mask]))
        results.append(
            {
                "bin_index": idx,
                "bin_low": low,
                "bin_high": high,
                "count": int(np.sum(mask)),
                "mean_pred": mean_pred,
                "empirical_rate": empirical_rate,
            }
        )
    return results


def top_terms_binary(
    vectorizer: TfidfVectorizer, model: LogisticRegression, top_k: int = 20
) -> dict[str, list[dict[str, float]]]:
    feature_names = vectorizer.get_feature_names_out()
    coef = model.coef_[0]
    positive_idx = np.argsort(coef)[-top_k:][::-1]
    negative_idx = np.argsort(coef)[:top_k]

    return {
        "viral": [
            {"term": feature_names[i], "weight": float(coef[i])} for i in positive_idx
        ],
        "not_viral": [
            {"term": feature_names[i], "weight": float(-coef[i])} for i in negative_idx
        ],
    }


def top_terms_multiclass(
    vectorizer: TfidfVectorizer, model: LogisticRegression, top_k: int = 20
) -> dict[str, list[dict[str, float]]]:
    feature_names = vectorizer.get_feature_names_out()
    output: dict[str, list[dict[str, float]]] = {}
    for class_index, class_name in enumerate(model.classes_):
        coef = model.coef_[class_index]
        top_idx = np.argsort(coef)[-top_k:][::-1]
        output[str(class_name)] = [
            {"term": feature_names[i], "weight": float(coef[i])} for i in top_idx
        ]
    return output


def quick_tuning_results(
    task_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int,
    is_binary: bool,
) -> list[dict[str, Any]]:
    configs = [
        {"max_features": 30_000, "ngram_range": (1, 1), "c": 0.5},
        {"max_features": 30_000, "ngram_range": (1, 2), "c": 1.0},
        {"max_features": 60_000, "ngram_range": (1, 1), "c": 1.0},
        {"max_features": 60_000, "ngram_range": (1, 2), "c": 2.0},
    ]

    if len(X_train) > 60_000:
        sample_size = 60_000
        sample_idx = np.linspace(0, len(X_train) - 1, sample_size, dtype=int)
        X_train_work = X_train[sample_idx]
        y_train_work = y_train[sample_idx]
    else:
        X_train_work = X_train
        y_train_work = y_train

    if len(X_test) > 25_000:
        sample_size = 25_000
        sample_idx = np.linspace(0, len(X_test) - 1, sample_size, dtype=int)
        X_test_work = X_test[sample_idx]
        y_test_work = y_test[sample_idx]
    else:
        X_test_work = X_test
        y_test_work = y_test

    print(f"Running lightweight hyperparameter comparison for {task_name}...")
    results: list[dict[str, Any]] = []
    for cfg in configs:
        vectorizer = TfidfVectorizer(
            max_features=cfg["max_features"],
            ngram_range=cfg["ngram_range"],
            min_df=2,
            stop_words="english",
        )
        if is_binary:
            model = LogisticRegression(
                max_iter=1200,
                solver="liblinear",
                class_weight="balanced",
                random_state=random_state,
                C=cfg["c"],
            )
        else:
            model = LogisticRegression(
                max_iter=1500,
                solver="lbfgs",
                random_state=random_state,
                C=cfg["c"],
            )

        train_vec = vectorizer.fit_transform(X_train_work)
        test_vec = vectorizer.transform(X_test_work)
        model.fit(train_vec, y_train_work)
        pred = model.predict(test_vec)
        if is_binary:
            score = float(f1_score(y_test_work, pred, average="binary", zero_division=0))
        else:
            score = float(f1_score(y_test_work, pred, average="macro", zero_division=0))

        results.append(
            {
                "max_features": int(cfg["max_features"]),
                "ngram_range": f"{cfg['ngram_range'][0]}-{cfg['ngram_range'][1]}",
                "c": float(cfg["c"]),
                "score_name": "f1_binary" if is_binary else "f1_macro",
                "score_value": score,
            }
        )

    results.sort(key=lambda item: item["score_value"], reverse=True)
    return results


def train_reddit_teacher(
    reddit_df: pd.DataFrame, random_state: int
) -> tuple[TfidfVectorizer, LogisticRegression, dict[str, Any], dict[str, Any]]:
    text_values = to_text_array(reddit_df["post_text"])
    label_values = reddit_df["viral_label"].astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        text_values,
        label_values,
        test_size=0.2,
        random_state=random_state,
        stratify=label_values,
    )

    vectorizer = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    model = LogisticRegression(
        max_iter=1200, solver="liblinear", class_weight="balanced", random_state=random_state
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    y_prob = model.predict_proba(X_test_vec)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)
    metrics = {
        "f1_binary": float(f1_score(y_test, y_pred, average="binary", zero_division=0)),
        "classification_report": evaluate_classifier(y_test, y_pred),
        "avg_predicted_probability": float(np.mean(y_prob)),
    }
    eval_data = {
        "confusion_matrix": cm.astype(int).tolist(),
        "roc_curve": downsample_curve(fpr, tpr),
        "pr_curve": downsample_curve(recall_curve, precision_curve),
        "calibration_bins": calibration_bins(y_test, y_prob, num_bins=10),
    }
    return (
        vectorizer,
        model,
        metrics,
        eval_data,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sentiment and virality models.")
    parser.add_argument(
        "--processed-dir",
        default="/Users/eshaankaipa/Downloads/cisfinalproject/data/processed",
        help="Path with prepared CSV files",
    )
    parser.add_argument(
        "--models-dir",
        default="/Users/eshaankaipa/Downloads/cisfinalproject/models",
        help="Path to write model artifacts",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--virality-quantile",
        type=float,
        default=0.9,
        help="Quantile threshold for viral label",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    processed_dir = Path(args.processed_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    reddit_path = processed_dir / "reddit_sampled.csv"
    twitter_path = processed_dir / "twitter_sampled.csv"
    sentiment_path = processed_dir / "sentiment_training.csv"

    for needed in (reddit_path, twitter_path, sentiment_path):
        if not needed.is_file():
            raise FileNotFoundError(f"Missing processed file: {needed}")

    reddit_df = pd.read_csv(reddit_path, low_memory=False, dtype={"post_id": "string"})
    twitter_df = pd.read_csv(twitter_path, low_memory=False, dtype={"post_id": "string"})
    sentiment_df = pd.read_csv(
        sentiment_path, low_memory=False, dtype={"post_id": "string"}
    )

    reddit_df["engagement"] = (
        np.maximum(np.maximum(reddit_df["score"].fillna(0), reddit_df["ups"].fillna(0)), 0)
        .astype(float)
        .values
    )
    viral_threshold = float(reddit_df["engagement"].quantile(args.virality_quantile))
    reddit_df["viral_label"] = (reddit_df["engagement"] >= viral_threshold).astype(int)

    teacher_vectorizer, teacher_model, teacher_metrics, teacher_eval = train_reddit_teacher(
        reddit_df, args.random_state
    )

    twitter_probs = teacher_model.predict_proba(
        teacher_vectorizer.transform(to_text_array(twitter_df["post_text"]))
    )[:, 1]
    twitter_df["teacher_prob_viral"] = twitter_probs
    twitter_df["teacher_confidence"] = np.abs(twitter_probs - 0.5) * 2

    confidence_cutoff = 0.8
    min_proxy_rows = 8_000
    for cutoff in (0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.0):
        candidate = twitter_df[twitter_df["teacher_confidence"] >= cutoff]
        if len(candidate) >= min_proxy_rows:
            confidence_cutoff = cutoff
            break

    twitter_proxy = twitter_df[twitter_df["teacher_confidence"] >= confidence_cutoff].copy()
    twitter_proxy["viral_label"] = (twitter_proxy["teacher_prob_viral"] >= 0.5).astype(int)
    twitter_proxy["label_source"] = "proxy_twitter"

    reddit_virality = reddit_df[["post_text", "viral_label"]].copy()
    reddit_virality["label_source"] = "true_reddit"

    virality_train_df = pd.concat(
        [
            reddit_virality[["post_text", "viral_label", "label_source"]],
            twitter_proxy[["post_text", "viral_label", "label_source"]],
        ],
        ignore_index=True,
    )
    virality_train_df = virality_train_df[virality_train_df["post_text"].notna()].copy()

    X_train, X_test, y_train, y_test, source_train, source_test = train_test_split(
        to_text_array(virality_train_df["post_text"]),
        virality_train_df["viral_label"].astype(int).to_numpy(),
        virality_train_df["label_source"].astype(str).to_numpy(dtype=object),
        test_size=0.2,
        random_state=args.random_state,
        stratify=virality_train_df["viral_label"].astype(int).to_numpy(),
    )

    virality_vectorizer_eval = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    virality_model_eval = LogisticRegression(
        max_iter=1200, solver="liblinear", class_weight="balanced", random_state=args.random_state
    )
    X_train_vec = virality_vectorizer_eval.fit_transform(X_train)
    X_test_vec = virality_vectorizer_eval.transform(X_test)
    virality_model_eval.fit(X_train_vec, y_train)
    y_test_pred = virality_model_eval.predict(X_test_vec)
    y_test_prob = virality_model_eval.predict_proba(X_test_vec)[:, 1]
    virality_cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    virality_fpr, virality_tpr, _ = roc_curve(y_test, y_test_prob)
    virality_precision, virality_recall, _ = precision_recall_curve(y_test, y_test_prob)
    virality_precision_class, virality_recall_class, virality_f1_class, _ = (
        precision_recall_fscore_support(y_test, y_test_pred, labels=[0, 1], zero_division=0)
    )

    virality_metrics = {
        "overall": evaluate_classifier(y_test, y_test_pred),
    }
    virality_source_eval: dict[str, Any] = {}
    for source_name in ("true_reddit", "proxy_twitter"):
        mask = source_test == source_name
        if np.any(mask):
            report = evaluate_classifier(y_test[mask], y_test_pred[mask])
            source_cm = confusion_matrix(y_test[mask], y_test_pred[mask], labels=[0, 1])
            virality_metrics[source_name] = report
            virality_source_eval[source_name] = {
                "confusion_matrix": source_cm.astype(int).tolist(),
                "classification_report": report,
            }

    virality_tuning = quick_tuning_results(
        task_name="virality",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        random_state=args.random_state,
        is_binary=True,
    )

    # Final fit on all available virality training rows for deployment
    virality_vectorizer = TfidfVectorizer(
        max_features=60_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    virality_model = LogisticRegression(
        max_iter=1200, solver="liblinear", class_weight="balanced", random_state=args.random_state
    )
    X_all_viral = virality_vectorizer.fit_transform(
        to_text_array(virality_train_df["post_text"])
    )
    virality_model.fit(X_all_viral, virality_train_df["viral_label"].astype(int).to_numpy())

    sentiment_df = sentiment_df[sentiment_df["post_text"].notna()].copy()
    sentiment_labels = sorted(sentiment_df["sentiment_label"].unique().tolist())

    s_X_train, s_X_test, s_y_train, s_y_test = train_test_split(
        to_text_array(sentiment_df["post_text"]),
        sentiment_df["sentiment_label"].astype(str).to_numpy(dtype=object),
        test_size=0.2,
        random_state=args.random_state,
        stratify=sentiment_df["sentiment_label"].astype(str).to_numpy(dtype=object),
    )

    sentiment_vectorizer_eval = TfidfVectorizer(
        max_features=80_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    sentiment_model_eval = LogisticRegression(
        max_iter=1500,
        solver="lbfgs",
        random_state=args.random_state,
    )
    s_train_vec = sentiment_vectorizer_eval.fit_transform(s_X_train)
    s_test_vec = sentiment_vectorizer_eval.transform(s_X_test)
    sentiment_model_eval.fit(s_train_vec, s_y_train)
    s_y_pred = sentiment_model_eval.predict(s_test_vec)
    s_y_prob = sentiment_model_eval.predict_proba(s_test_vec)
    sentiment_cm = confusion_matrix(s_y_test, s_y_pred, labels=sentiment_labels)
    sentiment_precision, sentiment_recall, sentiment_f1, _ = precision_recall_fscore_support(
        s_y_test, s_y_pred, labels=sentiment_labels, zero_division=0
    )

    sentiment_metrics = {
        "macro_f1": float(f1_score(s_y_test, s_y_pred, average="macro", zero_division=0)),
        "overall": evaluate_classifier(s_y_test, s_y_pred, sentiment_labels),
    }
    sentiment_tuning = quick_tuning_results(
        task_name="sentiment",
        X_train=s_X_train,
        y_train=s_y_train,
        X_test=s_X_test,
        y_test=s_y_test,
        random_state=args.random_state,
        is_binary=False,
    )

    sentiment_vectorizer = TfidfVectorizer(
        max_features=80_000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    sentiment_model = LogisticRegression(
        max_iter=1500,
        solver="lbfgs",
        random_state=args.random_state,
    )
    X_all_sentiment = sentiment_vectorizer.fit_transform(
        to_text_array(sentiment_df["post_text"])
    )
    sentiment_model.fit(
        X_all_sentiment, sentiment_df["sentiment_label"].astype(str).to_numpy(dtype=object)
    )

    virality_training_path = processed_dir / "virality_training.csv"
    virality_train_df.to_csv(virality_training_path, index=False)

    joblib.dump(sentiment_vectorizer, models_dir / "sentiment_vectorizer.joblib")
    joblib.dump(sentiment_model, models_dir / "sentiment_model.joblib")
    joblib.dump(virality_vectorizer, models_dir / "virality_vectorizer.joblib")
    joblib.dump(virality_model, models_dir / "virality_model.joblib")
    joblib.dump(teacher_vectorizer, models_dir / "virality_teacher_vectorizer.joblib")
    joblib.dump(teacher_model, models_dir / "virality_teacher_model.joblib")

    feature_terms = {
        "sentiment": top_terms_multiclass(sentiment_vectorizer, sentiment_model, top_k=20),
        "virality": top_terms_binary(virality_vectorizer, virality_model, top_k=20),
    }
    (models_dir / "feature_terms.json").write_text(
        json.dumps(feature_terms, indent=2), encoding="utf-8"
    )

    eval_artifacts = {
        "virality": {
            "overall": {
                "confusion_matrix": virality_cm.astype(int).tolist(),
                "classification_report": virality_metrics["overall"],
                "roc_curve": downsample_curve(virality_fpr, virality_tpr),
                "pr_curve": downsample_curve(virality_recall, virality_precision),
                "calibration_bins": calibration_bins(y_test, y_test_prob, num_bins=10),
                "class_metrics": [
                    {
                        "label": "not_viral",
                        "precision": float(virality_precision_class[0]),
                        "recall": float(virality_recall_class[0]),
                        "f1": float(virality_f1_class[0]),
                    },
                    {
                        "label": "viral",
                        "precision": float(virality_precision_class[1]),
                        "recall": float(virality_recall_class[1]),
                        "f1": float(virality_f1_class[1]),
                    },
                ],
            },
            "by_source": virality_source_eval,
            "teacher": teacher_eval,
            "hyperparameter_trials": virality_tuning,
        },
        "sentiment": {
            "overall": {
                "confusion_matrix": sentiment_cm.astype(int).tolist(),
                "classification_report": sentiment_metrics["overall"],
                "class_metrics": [
                    {
                        "label": str(label),
                        "precision": float(sentiment_precision[idx]),
                        "recall": float(sentiment_recall[idx]),
                        "f1": float(sentiment_f1[idx]),
                    }
                    for idx, label in enumerate(sentiment_labels)
                ],
            },
            "hyperparameter_trials": sentiment_tuning,
            "class_probability_summary": {
                str(label): float(np.mean(s_y_prob[:, idx]))
                for idx, label in enumerate(sentiment_model_eval.classes_)
            },
        },
    }
    (models_dir / "eval_artifacts.json").write_text(
        json.dumps(eval_artifacts, indent=2), encoding="utf-8"
    )

    metadata = {
        "virality_threshold_quantile": args.virality_quantile,
        "virality_threshold_value": viral_threshold,
        "proxy_confidence_cutoff": confidence_cutoff,
        "dataset_counts": {
            "reddit_rows": int(len(reddit_df)),
            "twitter_rows": int(len(twitter_df)),
            "twitter_proxy_rows": int(len(twitter_proxy)),
            "virality_training_rows": int(len(virality_train_df)),
            "sentiment_training_rows": int(len(sentiment_df)),
        },
        "label_sets": {
            "sentiment_labels": sentiment_labels,
            "virality_labels": ["not_viral", "viral"],
        },
        "feature_space": {
            "sentiment_vectorizer": {
                "max_features": 80_000,
                "ngram_range": [1, 2],
                "min_df": 2,
                "vocabulary_size": int(len(sentiment_vectorizer.vocabulary_)),
            },
            "virality_vectorizer": {
                "max_features": 60_000,
                "ngram_range": [1, 2],
                "min_df": 2,
                "vocabulary_size": int(len(virality_vectorizer.vocabulary_)),
            },
        },
        "metrics": {
            "reddit_teacher": teacher_metrics,
            "virality_final": virality_metrics,
            "sentiment_final": sentiment_metrics,
        },
        "artifact_files": [
            "model_metadata.json",
            "eval_artifacts.json",
            "feature_terms.json",
        ],
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("Training complete.")
    print(f"Saved model artifacts to: {models_dir}")
    print(f"Saved virality training table to: {virality_training_path}")
    print(f"Saved evaluation artifacts to: {models_dir / 'eval_artifacts.json'}")
    print(f"Saved feature terms to: {models_dir / 'feature_terms.json'}")
    print(
        "Key counts: "
        f"sentiment={len(sentiment_df):,}, "
        f"virality={len(virality_train_df):,}, "
        f"twitter_proxy={len(twitter_proxy):,}"
    )
    print(
        "Macro F1 (sentiment eval): "
        f"{sentiment_metrics['macro_f1']:.4f} | "
        f"Binary F1 (reddit teacher eval): {teacher_metrics['f1_binary']:.4f}"
    )


if __name__ == "__main__":
    main()
