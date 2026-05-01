# Sentiment + Virality Predictor (Twitter + Reddit)

This project trains two text classifiers from your provided datasets:

- **Sentiment classifier**: predicts `negative` / `neutral` / `positive`
- **Virality classifier**: predicts `viral` / `not_viral`

It uses exactly **50,000 sampled rows per source dataset**:

- `comments_positive.csv` (50,000)
- `comments_negative.csv` (50,000)
- `twitter_dataset.csv` (50,000)

## Project files

- `prepare_data.py`: reproducible sampling + cleaned training tables
- `train_models.py`: virality pseudo-labeling, training, evaluation, model export
- `app.py`: Streamlit app for single/batch predictions
- `data/processed/`: sampled and derived datasets
- `models/`: trained models, vectorizers, and metadata
- `EDA_EVALUATION.md`: EDA summary and metrics

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run pipeline

```bash
python3 prepare_data.py
python3 train_models.py
```

## Launch app

```bash
streamlit run app.py
```

## App usage

1. Choose **Single post** to paste one social media post.
2. Choose **Upload file** to score many posts from `.txt` or `.csv`.
3. Outputs include:
   - predicted sentiment + confidence
   - predicted virality + confidence
   - virality probability

## Modeling notes

- Virality ground truth is available on Reddit via engagement metrics (`score`, `ups`).
- Twitter has no direct engagement labels in this dataset, so virality labels are generated via a Reddit-trained teacher model and confidence filtering.
- The selected virality threshold is top 10% engagement (p90) on sampled Reddit data.

## Reproducibility

- Sampling and train/test splits use fixed random seeds.
- Run metadata and metrics are saved in `models/model_metadata.json`.
