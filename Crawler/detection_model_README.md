# Web Crawler Intrusion Detection Model

Two-stage detection module built for the team's crawler pipeline:
1. **URL Pre-Filter (`url_malware_model.joblib`)**: Trained on `merged_urls_expanded.csv` (`label,url,source`, 1,003,076 rows) using character n-gram TF-IDF + `SGDClassifier(loss="log_loss")`.
2. **DOM/JS Classifier (`dom_intrusion_model.joblib`)**: Trained on labeled `extracted_features.csv` rows (`error` blank) using the 28 features emitted by `crawler.py`.

## Quick Start
```bash
pip install -r requirements.txt
python detection_model/train.py --mode url --url-csv data/merged_urls_expanded.csv
```

When `extracted_features.csv` has verified `0`/`1` labels across both classes:
```bash
python detection_model/train.py --mode dom --dom-csv data/extracted_features.csv
```
