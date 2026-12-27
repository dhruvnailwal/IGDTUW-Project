from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

FEATURE_COLS = [
    "url_length", "domain_length", "is_ip_address", "uses_https",
    "cross_domain_redirect", "num_subdomains", "num_digits_in_url",
    "num_special_chars", "suspicious_tld", "scripts_count",
    "external_scripts_count", "iframes_count", "hidden_iframes_count",
    "forms_count", "password_forms_external_action", "links_count",
    "external_links_ratio", "meta_refresh_redirect",
    "risky_download_links_count", "js_length", "js_entropy",
    "has_eval", "has_atob", "has_from_char_code",
    "has_document_write", "has_unescape", "has_hex_encoding",
    "has_redirect_logic",
]


class HybridIntrusionDetector:
    """Two-stage detector: fast URL pre-filter + optional DOM/JS feature classifier."""

    def __init__(
        self,
        url_model_path: str | Path | None = "artifacts/url_malware_model.joblib",
        dom_model_path: str | Path | None = "artifacts/dom_intrusion_model.joblib",
    ) -> None:
        self.url_bundle = (
            joblib.load(url_model_path)
            if url_model_path and Path(url_model_path).exists()
            else None
        )
        self.dom_bundle = (
            joblib.load(dom_model_path)
            if dom_model_path and Path(dom_model_path).exists()
            else None
        )

    def score_urls(self, urls: Iterable[str]) -> list[dict]:
        url_list = [u.strip().lower() for u in urls]
        if not url_list:
            return []
        if not self.url_bundle:
            return [{"url": u, "url_risk": 0.0, "verdict": "unknown"} for u in url_list]

        pipe = self.url_bundle["pipeline"]
        med = self.url_bundle.get("threshold_medium", 0.45)
        high = self.url_bundle.get("threshold_high", 0.75)
        probs = pipe.predict_proba(url_list)[:, 1]

        out = []
        for u, p in zip(url_list, probs):
            prob = float(p)
            verdict = "high" if prob >= high else ("medium" if prob >= med else "low")
            out.append({"url": u, "url_risk": round(prob, 4), "verdict": verdict})
        return out

    def score_feature_rows(self, rows: Iterable) -> list[dict]:
        row_list = list(rows)
        if not row_list or not self.dom_bundle:
            return []

        df = pd.DataFrame([asdict(r) if hasattr(r, "__dataclass_fields__") else dict(r) for r in row_list])
        if "error" in df.columns:
            df = df[df["error"].fillna("").astype(str).str.strip() == ""].copy()
        if df.empty:
            return []

        features = self.dom_bundle.get("features", FEATURE_COLS)
        med = self.dom_bundle.get("threshold_medium", 0.45)
        high = self.dom_bundle.get("threshold_high", 0.75)
        model = self.dom_bundle["model"]

        X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        probs = model.predict_proba(X)[:, 1]

        results = []
        for (_, rec), p in zip(df.iterrows(), probs):
            prob = float(p)
            verdict = "high" if prob >= high else ("medium" if prob >= med else "low")
            results.append(
                {
                    "url": rec.get("url", ""),
                    "final_url": rec.get("final_url", ""),
                    "dom_risk": round(prob, 4),
                    "verdict": verdict,
                }
            )
        return results
