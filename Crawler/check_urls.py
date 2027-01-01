from detection_model_inference import HybridIntrusionDetector

urls = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://github.com",
    "https://allegro.kategoria-43556.cfd",
    "https://allegro.addwbss.top",
    "https://login-verify-update-account.xyz/auth",
]

det = HybridIntrusionDetector(
    url_model_path="artifacts/url_malware_model.joblib",
    dom_model_path=None,
)
scores = det.score_urls(urls)

if scores and isinstance(scores[0], dict):
    print("Keys returned:", list(scores[0].keys()))
    print("Sample output:", scores[0])
    print()

print(f"{'VERDICT':<12} {'SCORE':<8} URL")
print("-" * 70)
for url, score in zip(urls, scores):
    if isinstance(score, dict):
        prob = next(
            (float(score[k]) for k in ("url_probability", "probability", "risk_score", "score", "prob", "url_score") if k in score),
            None,
        )
        if prob is None:
            # Fallback to the first numeric value in the dict
            prob = next((float(v) for v in score.values() if isinstance(v, (int, float))), 0.0)
    else:
        prob = float(score)
    verdict = "MALICIOUS" if prob >= 0.5 else "SAFE"
    print(f"{verdict:<12} {prob:<8.4f} {url}")
