# CIS 2450 — Virality + sentiment (Kaggle-first)

Binary **virality** (proposal: engagement percentile within platform; no engagement as model inputs) and a second binary **sentiment** model (Kaggle gold labels → positive vs not). **Streamlit** dashboard uses a dark operations layout with sidebar filters, stacked source charts, record explorer, and a post analyzer (text + optional screenshot OCR).

## Feature leakage (proposal)

Engagement counts are used **only** to define `viral` for rows with `has_engagement=1`. Models use VADER + text stats + time + subreddit/platform — not raw like/retweet/upvote counts.

## Setup

```bash
cd cis2450project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Use `PIP_REQUIRE_HASHES=0 pip install -r requirements.txt` if pip enforces hashes.

## Primary workflow: Kaggle CSVs

1. Download the two active datasets (see [data/kaggle/README.md](data/kaggle/README.md)) into `data/kaggle/...`.
2. Adjust [config/kaggle_sources.yml](config/kaggle_sources.yml) if your unzip paths differ.
3. Build raw JSONL, merge, train **both** targets:

```bash
python -m src.load_kaggle_sources --config config/kaggle_sources.yml --min-rows-per-source 50000
python -m src.preprocess
python -m src.train
python -m src.train_sentiment
streamlit run dashboard/app.py
```

- **Virality** training uses only rows with **`has_engagement`** (any mapped like/retweet/score/comment &gt; 0 per platform rules in `src/load_kaggle_sources.py`).
- **Sentiment** training uses rows with a mapped **`sent_label`** from `sentiment_raw` (see `sentiment` block in the YAML).
- Loader/training enforce **50,000+ rows per non-fixture dataset source** by default (`MIN_ROWS_PER_SOURCE`).
- Current policy excludes the small `kashish_social_media_sentiments` source and keeps:
  - `alyahmed_reddit_sentiment` (if below 50k, loader upsamples with replacement to 50k)
  - `sohum_multi_platform_sentiment` (already above 50k)

Small **fixture** CSVs under `data/kaggle/fixtures/` are included so the loader runs out of the box; replace with real Kaggle files for your report.

### Augmentation disclosure (report note)

To satisfy the minimum-row requirement, `alyahmed_reddit_sentiment` may be **bootstrapped (sampled with replacement)** to 50,000 rows in `src/load_kaggle_sources.py`. Augmented rows get unique IDs (`:augNNNNNN`). Mention this in your report limitations because recycled samples can inflate confidence and reduce variance realism.

For local smoke tests with fixtures:

```bash
python -m src.load_kaggle_sources --include-fixtures --min-rows-per-source 1
```

### Dataset links (Kaggle terms apply)

- [Social Media Sentiments Analysis Dataset](https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset)
- [Reddit Sentiment Analysis Dataset for NLP Projects](https://www.kaggle.com/datasets/alyahmedts13/reddit-sentiment-analysis-dataset-for-nlp-projects)
- [Multi-Platform Social Sentiment Evolution](https://www.kaggle.com/datasets/sohumgokhale/multi-platform-social-sentiment-evolution)

## Optional: live Reddit / X APIs

Fill `.env` and run `python -m src.collect_reddit` / `collect_x` before `preprocess` if you still want API pulls.

## Legacy: Hugging Face preload

`python -m src.preload_public_datasets` is **deprecated** for this branch; kept for older notebooks. Prefer Kaggle loader above.

## Outputs

| Artifact | Description |
|----------|-------------|
| `data/processed/unified.parquet` | All JSONL rows merged |
| `models/pipeline_{lr,rf}.joblib` | Virality classifiers |
| `models/metrics.json` | Virality metrics (+ row counts) |
| `models/viral_rf_test_eval.parquet` | Test predictions for dashboard |
| `models/pipeline_*_sentiment.joblib` | Sentiment classifiers |
| `models/metrics_sentiment.json` | Sentiment metrics |
| `models/sentiment_rf_test_eval.parquet` | Sentiment test preds |

## Dashboard

```bash
streamlit run dashboard/app.py
```

**OCR** (optional): install [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) (e.g. `brew install tesseract`) and `pip install pytesseract Pillow`.

## Project layout

- `config/kaggle_sources.yml` — glob paths + column mapping
- `src/load_kaggle_sources.py` — CSV → `data/raw/kaggle_merged.jsonl`
- `src/sentiment_labels.py` — raw label → binary `sent_label`
- `src/preprocess.py` — JSONL → `unified.parquet`
- `src/features.py`, `src/labels.py` — features + virality labels
- `src/train.py` — virality (gated on `has_engagement`)
- `src/train_sentiment.py` — sentiment (Kaggle labels)
- `src/predict.py` — `predict_proba_viral` / `predict_proba_sentiment`
- `dashboard/app.py` — dark operations-style dashboard + analyzer

## Course alignment

- Binary classification, **class weights**, stratified CV
- **Logistic regression** + **random forest**
- **Accuracy**, **log loss**, **F1**; confusion summaries for the dashboard
