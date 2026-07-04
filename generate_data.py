"""
Generates a synthetic but realistic search-relevance dataset:
queries -> candidate documents -> engineered features -> graded relevance label (0-3).

Mimics the structure of real LTR datasets (e.g. MSLR-WEB10K / MS MARCO):
qid, features..., relevance label. Includes deliberately messy rows to
force real data-quality decisions (documented in README).
"""

from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N_QUERIES = 300
MIN_DOCS, MAX_DOCS = 5, 20

rows = []

for qid in range(N_QUERIES):
    n_docs = rng.integers(MIN_DOCS, MAX_DOCS + 1)
    query_len = rng.integers(1, 6)

    for did in range(n_docs):
        # --- engineered features (proxy for real IR features) ---
        bm25 = rng.gamma(2.0, 2.0)                       # lexical match score
        tfidf_cos = np.clip(rng.normal(0.3, 0.2), 0, 1)  # semantic-ish similarity
        doc_len = rng.integers(20, 500)
        click_prior = np.clip(rng.beta(2, 8), 0, 1)      # historical CTR prior
        title_match = rng.integers(0, 2)                 # binary exact match signal
        freshness_days = rng.integers(0, 3000)

        # --- true relevance is a noisy function of features (ground truth) ---
        score = (
            1.4 * bm25
            + 3.0 * tfidf_cos
            + 2.5 * click_prior
            + 1.2 * title_match
            - 0.0008 * freshness_days
            + rng.normal(0, 0.8)
        )

        # bucket into graded relevance 0-3
        rel = np.clip(np.digitize(score, [1.5, 3.0, 4.5]), 0, 3)

        rows.append(
            {
                "qid": qid,
                "doc_id": f"{qid}_{did}",
                "query_len": query_len,
                "bm25": bm25,
                "tfidf_cos": tfidf_cos,
                "doc_len": doc_len,
                "click_prior": click_prior,
                "title_match": title_match,
                "freshness_days": freshness_days,
                "relevance": rel,
            }
        )

df = pd.DataFrame(rows)

# -------------------------------------------------------
# Inject realistic data quality problems
# -------------------------------------------------------

# 1. Duplicate rows (5%)
dupes = df.sample(frac=0.05, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# 2. Missing values in click_prior (3%)
mask = df.sample(frac=0.03, random_state=2).index
df.loc[mask, "click_prior"] = np.nan

# 3. Add a query with only one candidate document
df = pd.concat(
    [
        df,
        pd.DataFrame(
            [
                {
                    "qid": 9999,
                    "doc_id": "9999_0",
                    "query_len": 2,
                    "bm25": 1.0,
                    "tfidf_cos": 0.1,
                    "doc_len": 50,
                    "click_prior": 0.1,
                    "title_match": 0,
                    "freshness_days": 10,
                    "relevance": 1,
                }
            ]
        ),
    ],
    ignore_index=True,
)

# -------------------------------------------------------
# Save dataset (cross-platform)
# -------------------------------------------------------

output_file = Path(__file__).parent / "raw_data.csv"
df.to_csv(output_file, index=False)

print(f"Dataset saved to: {output_file}")
print(f"Generated {len(df)} rows across {df['qid'].nunique()} queries.")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"Nulls in click_prior: {df['click_prior'].isna().sum()}")