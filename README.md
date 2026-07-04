# Search Relevance Ranking — From Raw Logs to Ranked Results

A compact applied-science project: take a fuzzy product problem ("show more
relevant results higher"), formalize it as a Learning-to-Rank task, clean a
realistically messy dataset, engineer features, benchmark a model ladder,
and serve the result via a prototype API.

## Problem framing
**Scenario:** users issue a query and see a list of candidate documents.
**ML task:** Learning-to-Rank (pairwise), not classification — because what
matters is relative order within a query, not an absolute label, and graded
relevance (0-3) with position-sensitive metrics (NDCG) captures that.
**Success metric:** NDCG@10.

## Data
`generate_data.py` builds a synthetic but structurally realistic dataset
(qid, doc_id, 7 features, graded relevance 0-3), deliberately injected with:
duplicate rows, missing values, and single-candidate queries — the same
classes of problems you'd hit in a real search log dump.

## Data quality decisions (documented, not silent)
- Dropped exact `(qid, doc_id)` duplicates — 191 rows, pure signal duplication.
- Imputed missing `click_prior` with the **per-query median** (CTR priors are
  query-specific; a global mean would blur cold vs. hot queries), falling
  back to global median only if a whole group is missing it.
- Dropped queries with <2 candidate docs — ranking metrics are undefined
  for them.
- **Split by `qid`**, not randomly — a random split would leak documents
  from the same query across train/test and silently inflate metrics.

## Model ladder (`train.py`)
| Model | NDCG@10 |
|---|---|
| BM25 baseline (lexical only) | 0.983 |
| Pointwise Logistic Regression | 0.994 |
| XGBoost LambdaMART (pairwise) | 0.994 |

Feature importance (gain) shows `bm25` and `title_match` dominate, with
`freshness_days` and `tfidf_cos` as secondary signals — consistent with how
real ranking systems weight lexical match highest, with freshness/semantic
similarity as refinements.

## Error analysis
Identified the single worst-ranked held-out query and inspected its feature
rows directly (printed in `train.py` output). Hypothesis: documents with low
lexical/semantic match but high historical CTR get overweighted — suggesting
a genuine semantic embedding feature (not just TF-IDF cosine) would help
disambiguate near-ties. Documenting a **negative/partial result** here is
intentional — it mirrors the kind of "what I'd try next" reasoning expected
in a research setting.

## Prototype serving (`api.py`)
A FastAPI endpoint (`POST /rank`) takes a query ID + candidate documents with
feature values and returns them re-ranked by the trained model. Not built to
scale (that's out of scope for an intern-level prototype) — built to be
correct, documented, and easy for a teammate to extend.

## How to run
```bash
pip install -r requirements.txt
python3 generate_data.py   # build dataset
python3 train.py           # clean, split, train, evaluate, save model
uvicorn api:app --port 8000  # serve
# then: POST http://localhost:8000/rank
```

## What I'd do with more time
- Swap synthetic data for a real subset of MS MARCO / MSLR-WEB10K
- Add a real semantic embedding feature (sentence-transformers) instead of
  the TF-IDF-cosine proxy
- Try listwise LambdaRank (LightGBM) and compare against pairwise
- Add SHAP-based per-prediction explanations to the API response
