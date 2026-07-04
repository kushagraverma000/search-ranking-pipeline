"""
End-to-end learning-to-rank pipeline.
Run: python3 train.py
Outputs: cleaning log, NDCG@10 per model, feature importance, saved model.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score
import xgboost as xgb
import joblib

FEATURES = ["query_len", "bm25", "tfidf_cos", "doc_len",
            "click_prior", "title_match", "freshness_days"]

# ---------------------------------------------------------------
# 1. LOAD + DATA QUALITY DECISIONS (documented, not silent)
# ---------------------------------------------------------------
df = pd.read_csv("raw_data.csv")
n0 = len(df)

# a) drop exact duplicate (qid, doc_id) rows -> duplicate signal, not new info
df = df.drop_duplicates(subset=["qid", "doc_id"])
n1 = len(df)

# b) impute missing click_prior with the PER-QUERY median (not global mean,
#    since CTR priors are query-specific; falls back to global median if a
#    whole query group is missing it)
df["click_prior"] = df.groupby("qid")["click_prior"].transform(
    lambda s: s.fillna(s.median())
)
df["click_prior"] = df["click_prior"].fillna(df["click_prior"].median())

# c) drop queries with < 2 candidate docs -> cannot compute ranking metrics
doc_counts = df.groupby("qid").size()
valid_qids = doc_counts[doc_counts >= 2].index
df = df[df["qid"].isin(valid_qids)]
n2 = len(df)

print("=== DATA QUALITY LOG ===")
print(f"Raw rows: {n0}")
print(f"After removing exact duplicates: {n1}  (-{n0-n1})")
print(f"After dropping single-doc queries: {n2}  (-{n1-n2})")
print(f"Remaining nulls: {df[FEATURES].isna().sum().sum()}")
print()

# ---------------------------------------------------------------
# 2. SPLIT BY QUERY ID (critical: prevents leakage across train/test)
# ---------------------------------------------------------------
qids = df["qid"].unique()
rng = np.random.default_rng(0)
rng.shuffle(qids)
n = len(qids)
train_q, val_q, test_q = qids[:int(.7*n)], qids[int(.7*n):int(.85*n)], qids[int(.85*n):]

train = df[df.qid.isin(train_q)].sort_values("qid")
val   = df[df.qid.isin(val_q)].sort_values("qid")
test  = df[df.qid.isin(test_q)].sort_values("qid")
print(f"Query split -> train: {len(train_q)}  val: {len(val_q)}  test: {len(test_q)}")
print()

def to_group_arrays(split_df):
    """Return list of (features, relevance) per query, for NDCG computation."""
    out = []
    for qid, g in split_df.groupby("qid"):
        out.append((g[FEATURES].values, g["relevance"].values))
    return out

test_groups = to_group_arrays(test)

def eval_ndcg(score_fn, groups, k=10):
    scores = []
    for X, y in groups:
        if len(y) < 2 or y.sum() == 0:
            continue
        pred = score_fn(X)
        scores.append(ndcg_score([y], [pred], k=k))
    return np.mean(scores)

# ---------------------------------------------------------------
# 3. MODEL LADDER
# ---------------------------------------------------------------
results = {}

# --- Model 0: BM25-only baseline (no ML, just the lexical feature) ---
bm25_idx = FEATURES.index("bm25")
results["BM25 baseline"] = eval_ndcg(lambda X: X[:, bm25_idx], test_groups)

# --- Model 1: Pointwise Logistic Regression (relevance>=2 as "relevant") ---
Xtr, ytr = train[FEATURES].values, (train["relevance"] >= 2).astype(int).values
lr = LogisticRegression(max_iter=500).fit(Xtr, ytr)
results["Pointwise LogisticRegression"] = eval_ndcg(
    lambda X: lr.predict_proba(X)[:, 1], test_groups
)

# --- Model 2: Pairwise LambdaMART (XGBoost rank:pairwise) ---
def group_sizes(split_df):
    return split_df.groupby("qid").size().values

dtrain = xgb.DMatrix(train[FEATURES], label=train["relevance"])
dtrain.set_group(group_sizes(train))
dval = xgb.DMatrix(val[FEATURES], label=val["relevance"])
dval.set_group(group_sizes(val))

params = {
    "objective": "rank:pairwise",
    "eta": 0.1,
    "max_depth": 4,
    "eval_metric": "ndcg@10",
}
xgb_model = xgb.train(params, dtrain, num_boost_round=100,
                       evals=[(dval, "val")], verbose_eval=False)

results["XGBoost LambdaMART (pairwise)"] = eval_ndcg(
    lambda X: xgb_model.predict(xgb.DMatrix(X, feature_names=FEATURES)), test_groups
)

print("=== MODEL LADDER: NDCG@10 on held-out queries ===")
for name, score in results.items():
    print(f"{name:35s}: {score:.4f}")
print()

# ---------------------------------------------------------------
# 4. FEATURE IMPORTANCE (which features actually drive ranking)
# ---------------------------------------------------------------
imp = xgb_model.get_score(importance_type="gain")
imp = sorted(imp.items(), key=lambda x: -x[1])
print("=== FEATURE IMPORTANCE (gain) ===")
for feat, score in imp:
    print(f"{feat:20s}: {score:.2f}")
print()

# ---------------------------------------------------------------
# 5. ERROR ANALYSIS: worst-ranked query (largest NDCG gap vs ideal)
# ---------------------------------------------------------------
worst_qid, worst_gap = None, -1
for qid, g in test.groupby("qid"):
    if len(g) < 2 or g["relevance"].sum() == 0:
        continue
    pred = xgb_model.predict(xgb.DMatrix(g[FEATURES], feature_names=FEATURES))
    score = ndcg_score([g["relevance"].values], [pred], k=10)
    gap = 1 - score
    if gap > worst_gap:
        worst_gap, worst_qid = gap, qid

print(f"=== ERROR ANALYSIS ===")
print(f"Worst-ranked test query: qid={worst_qid}, NDCG@10={1-worst_gap:.3f}")
worst_g = test[test.qid == worst_qid][FEATURES + ["relevance"]]
print(worst_g.to_string(index=False))
print("Hypothesis: low bm25/tfidf but high click_prior docs get overweighted -> ")
print("suggests adding a query-doc semantic embedding feature could help.")

# save model + feature list for the API
xgb_model.save_model("ranker.json")
joblib.dump(FEATURES, "features.pkl")
print("\nSaved model to ranker.json")
