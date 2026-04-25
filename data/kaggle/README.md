# Kaggle CSV drop zone

Download the three course datasets (Kaggle terms apply), unzip, and place CSV files so the globs in [`config/kaggle_sources.yml`](../config/kaggle_sources.yml) match.

## Download commands (requires [Kaggle API credentials](https://www.kaggle.com/docs/api))

```bash
cd /path/to/cis2450project
mkdir -p data/kaggle/kashishparmar02 data/kaggle/alyahmedts13 data/kaggle/sohumgokhale

kaggle datasets download -d kashishparmar02/social-media-sentiments-analysis-dataset -p data/kaggle/kashishparmar02/
unzip -o data/kaggle/kashishparmar02/*.zip -d data/kaggle/kashishparmar02/

kaggle datasets download -d alyahmedts13/reddit-sentiment-analysis-dataset-for-nlp-projects -p data/kaggle/alyahmedts13/
unzip -o data/kaggle/alyahmedts13/*.zip -d data/kaggle/alyahmedts13/

kaggle datasets download -d sohumgokhale/multi-platform-social-sentiment-evolution -p data/kaggle/sohumgokhale/
unzip -o data/kaggle/sohumgokhale/*.zip -d data/kaggle/sohumgokhale/
```

If unzip creates nested folders, either move `*.csv` up or edit `globs` in `config/kaggle_sources.yml`.

## Build `data/raw`

```bash
python -m src.load_kaggle_sources --config config/kaggle_sources.yml
python -m src.preprocess
python -m src.train
python -m src.train_sentiment
```

## Links

- [Social Media Sentiments Analysis Dataset](https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset)
- [Reddit Sentiment Analysis Dataset for NLP Projects](https://www.kaggle.com/datasets/alyahmedts13/reddit-sentiment-analysis-dataset-for-nlp-projects)
- [Multi-Platform Social Sentiment Evolution](https://www.kaggle.com/datasets/sohumgokhale/multi-platform-social-sentiment-evolution)
