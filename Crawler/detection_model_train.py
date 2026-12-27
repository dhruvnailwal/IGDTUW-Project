from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def train_url_model(csv_path: Path, out_path: Path, max_rows: int | None = None) -> dict:
    df = pd.read_csv(csv_path, usecols=["label", "url"])
    df = df.dropna(subset=["label", "url"]).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["url"] = df["url"].astype(str).str.strip().str.lower()
    df = df[df["url"].str.len() > 0]

    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        df["url"],
        df["label"],
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=200_000,
                    sublinear_tf=True,
                    lowercase=False,
                ),
            ),
            (
                "clf",
                SGDClassifier(
                    loss="log_loss",
                    class_weight="balanced",
                    alpha=1e-6,
                    max_iter=10,
                    tol=1e-3,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "rows_used": int(len(df)),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "report": classification_report(y_test, preds, digits=4, zero_division=0),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold_medium": 0.45,
            "threshold_high": 0.75,
            "metrics": {k: v for k, v in metrics.items() if k != "report"},
        },
        out_path,
    )
    return metrics


def train_dom_model(csv_path: Path, out_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = df[df["error"].fillna("").astype(str).str.strip() == ""].copy()
        df = df.drop(columns=["error"])

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    if len(df) < 20 or df["label"].nunique() < 2:
        raise ValueError(
            f"DOM model needs at least 20 labeled rows across both classes 0 and 1. "
            f"Got {len(df)} rows, counts={df['label'].value_counts().to_dict()}"
        )

    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    candidates = {
        "rf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=16,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hgb": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=8,
            random_state=42,
        ),
    }

    min_class = int(np.bincount(y_train).min())
    n_splits = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    best_name, best_score, best_model = "", -1.0, None
    for name, model in candidates.items():
        aucs = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            probs = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            aucs.append(roc_auc_score(y_train[va_idx], probs))
        mean_auc = float(np.mean(aucs))
        model.fit(X_train, y_train)
        if mean_auc > best_score:
            best_score, best_name, best_model = mean_auc, name, model

    probs = best_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "model_name": best_name,
        "rows_used": int(len(df)),
        "cv_roc_auc": round(best_score, 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "report": classification_report(y_test, preds, digits=4, zero_division=0),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_name,
            "model": best_model,
            "features": available_cols,
            "threshold_medium": 0.45,
            "threshold_high": 0.75,
        },
        out_path,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train URL and/or DOM intrusion detection models.")
    parser.add_argument("--mode", choices=["url", "dom", "both"], default="url")
    parser.add_argument("--url-csv", type=Path, default=Path("merged_urls_expanded.csv"))
    parser.add_argument("--dom-csv", type=Path, default=Path("extracted_features.csv"))
    parser.add_argument("--url-out", type=Path, default=Path("artifacts/url_malware_model.joblib"))
    parser.add_argument("--dom-out", type=Path, default=Path("artifacts/dom_intrusion_model.joblib"))
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    summary: dict = {}
    if args.mode in ("url", "both"):
        summary["url_model"] = train_url_model(args.url_csv, args.url_out, args.max_rows)
    if args.mode in ("dom", "both"):
        summary["dom_model"] = train_dom_model(args.dom_csv, args.dom_out)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
