"""Servicio web. Ejecutar: uvicorn app:app --host 0.0.0.0 --port $PORT"""
import json
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

import config
import pipelines
from ir_engine import MODELS

MAX_TOP_K = 1000
query_pipeline = pipelines.build_query_pipeline()
retriever = query_pipeline.get_component("retriever")
_meta = json.loads((config.INDEX_DIR / "corpus.json").read_text(encoding="utf-8"))
app = FastAPI(title="IR service (Haystack)", version="2.0")


class SearchRequest(BaseModel):
    query: str
    model: str = "bm25"
    top_k: int = Field(10, ge=1, le=MAX_TOP_K)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v):
        if not v.strip():
            raise ValueError("query no puede estar vacío")
        return v

    @field_validator("model")
    @classmethod
    def model_valid(cls, v):
        v = v.strip().lower()
        if v not in MODELS:
            raise ValueError("model debe ser 'bm25' o 'tfidf'")
        return v


class Result(BaseModel):
    rank: int
    document_id: str
    score: float
    title: str
    snippet: str


class SearchResponse(BaseModel):
    model: str
    results: List[Result]


@app.get("/health")
def health():
    return {"status": "ok", "corpus": _meta["source_url"], "documents": _meta["documents"],
            "vocabulary_size": _meta["vocabulary_size"], "models": list(MODELS)}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    out = query_pipeline.run({"retriever": {"query": req.query, "model": req.model, "top_k": req.top_k}})
    docs = out["retriever"]["documents"]
    return {"model": req.model, "results": [
        {"rank": d.meta["rank"], "document_id": d.id, "score": round(d.score, 6),
         "title": d.meta["title"], "snippet": d.content} for d in docs]}
