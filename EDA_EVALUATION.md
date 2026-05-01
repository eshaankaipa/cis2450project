# EDA + Evaluation Summary

## 1) Data preparation summary

Using `prepare_data.py` with sample size `50,000` per source:

- Source rows scanned:
  - Reddit positive: `2,000,000`
  - Reddit negative: `2,000,000`
  - Twitter: `3,142,403`
- Valid rows for sampling (non-empty text + known Twitter sentiment):
  - Reddit positive: `1,999,975`
  - Reddit negative: `1,999,933`
  - Twitter: `3,142,209`
- Final sampled rows:
  - Reddit total: `100,000` (`50,000` positive + `50,000` negative)
  - Twitter total: `50,000`
  - Sentiment training total: `150,000`

Twitter sentiment class distribution in sampled data:

- negative: `25,130`
- positive: `24,709`
- neutral: `161`

## 2) Feature engineering decisions

- Canonical text field: `post_text` (`text` for Reddit, `tweet` for Twitter).
- Sentiment labels:
  - Reddit labels inferred from source files.
  - Twitter labels mapped from numeric `sentiment`.
- Reddit virality target:
  - `engagement = max(score, ups, 0)`
  - `viral = 1` when `engagement >= p90 threshold`
  - Learned threshold on sampled Reddit: `238.0`
- Twitter virality proxy:
  - Train a Reddit-only virality teacher model.
  - Keep pseudo-labeled Twitter posts above confidence cutoff.
  - Cutoff selected: `0.5`
  - Proxy rows retained: `8,166`

## 3) Model training setup

- Text representation: TF-IDF with unigrams + bigrams.
- Models: Logistic Regression baselines.
- Persisted artifacts:
  - `models/sentiment_vectorizer.joblib`
  - `models/sentiment_model.joblib`
  - `models/virality_vectorizer.joblib`
  - `models/virality_model.joblib`
  - `models/virality_teacher_vectorizer.joblib`
  - `models/virality_teacher_model.joblib`
  - `models/model_metadata.json`

## 4) Evaluation snapshot

Sentiment model (`150,000` rows total):

- Holdout macro F1: `0.5340`
- Holdout accuracy: `0.6725`

Reddit teacher (virality proxy generator):

- Binary F1 on Reddit holdout: `0.2044`
- Accuracy: `0.7263`

Final virality model (Reddit true + Twitter proxy):

- Training rows: `108,166`
- Holdout accuracy (overall): `0.7659`
- Holdout macro F1 (overall): `0.5861`

## 5) Limitations and risks

- Virality labels for Twitter are pseudo labels (not ground truth).
- Virality class imbalance is strong; minority-class recall/precision tradeoff remains.
- Twitter `neutral` sentiment class is very small, which hurts neutral recall.
- Text-only modeling ignores media metadata, timing, and network effects that strongly affect real virality.

## 6) Suggested next improvements

- Add class balancing or focal-loss alternatives for virality minority class.
- Tune hyperparameters with cross-validation instead of single split.
- Introduce richer text models (e.g., transformer embeddings) and compare.
- Add richer features (post length, punctuation, hashtag counts, URL flags).
