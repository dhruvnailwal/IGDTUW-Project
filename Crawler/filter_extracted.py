from pathlib import Path

import pandas as pd

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "extracted_features.csv")

# Drop failed fetches (kind 1). Keep legitimate zeros (kinds 2 and 3).
df = df[df["error"].fillna("").astype(str).str.strip() == ""].copy()
df = df.drop(columns=["error"])

feature_cols = [c for c in df.columns if c not in ("url", "final_url", "label")]
X = df[feature_cols].astype(float)
y = df["label"] 