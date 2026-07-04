"""
Lightweight prototype API serving the trained LambdaMART ranker.
Run: uvicorn api:app --reload --port 8000
Test: POST /rank with a list of candidate documents (feature dicts).
Docs: http://localhost:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel
import xgboost as xgb
import joblib

app = FastAPI(title="Search Relevance Ranker (prototype)")

FEATURES = joblib.load("features.pkl")
model = xgb.Booster()
model.load_model("ranker.json")


class Document(BaseModel):
    doc_id: str
    query_len: float
    bm25: float
    tfidf_cos: float
    doc_len: float
    click_prior: float
    title_match: float
    freshness_days: float


class RankRequest(BaseModel):
    query_id: str
    documents: list[Document]


@app.post("/rank")
def rank(req: RankRequest):
    docs = req.documents
    X = [[getattr(d, f) for f in FEATURES] for d in docs]
    dmat = xgb.DMatrix(X, feature_names=FEATURES)
    scores = model.predict(dmat)
    ranked = sorted(
        zip([d.doc_id for d in docs], scores.tolist()),
        key=lambda x: -x[1]
    )
    return {
        "query_id": req.query_id,
        "ranked_results": [
            {"doc_id": did, "score": round(s, 4)} for did, s in ranked
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_features": FEATURES}
