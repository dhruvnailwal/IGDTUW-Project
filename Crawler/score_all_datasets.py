import pandas as pd
from detection_model_inference import HybridIntrusionDetector

det = HybridIntrusionDetector(
    url_model_path="artifacts/url_malware_model.joblib",
    dom_model_path=None,
)

def extract_prob(score):
    if isinstance(score, dict):
        for k in ("url_probability", "probability", "risk_score", "score", "prob", "url_score"):
            if k in score:
                return float(score[k])
        for v in score.values():
            if isinstance(v, (int, float)):
                return float(v)
        return 0.0
    return float(score)

def score_csv(input_csv, output_csv, url_col="url", batch_size=5000):
    print(f"\nScoring {input_csv} ...")
    df = pd.read_csv(input_csv, low_memory=False)
    urls = df[url_col].fillna("").astype(str).str.strip().tolist()

    probs = []
    for i in range(0, len(urls), batch_size):
        batch = urls[i : i + batch_size]
        scores = det.score_urls(batch)
        probs.extend(extract_prob(s) for s in scores)
        print(f"  Processed {min(i + batch_size, len(urls))}/{len(urls)}")

    out = df.copy()
    out["risk_score"] = probs
    out["verdict"] = ["MALICIOUS" if p >= 0.5 else "SAFE" for p in probs]
    out.to_csv(output_csv, index=False)

    counts = out["verdict"].value_counts().to_dict()
    print(f"Saved -> {output_csv}")
    print(f"Summary: {counts}")

# 1. Score the whole extracted_features (2).csv
score_csv("extracted_features (2).csv", "artifacts/extracted_features_predictions.csv")

# 2. Score the whole verified_online (1).csv
score_csv("verified_online (1).csv", "artifacts/verified_online_predictions.csv")
