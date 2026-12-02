"""Componentes Haystack. Envuelven el motor del examen (ir_text.py / ir_engine.py)."""
import gzip
import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import requests
from haystack import Document, component

from ir_engine import IRIndex, MODELS


# ----------------------------------------------------------------------------- carga
_HF_URL = re.compile(r"huggingface\.co/datasets/([^/\s]+/[^/?#\s]+)")
_HF_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def parse_hf_repo(source: str):
    """'https://huggingface.co/datasets/BeIR/nfcorpus' o 'BeIR/nfcorpus' -> 'BeIR/nfcorpus'; si no es HF -> None."""
    m = _HF_URL.search(source)
    if m:
        return m.group(1)
    if _HF_ID.match(source) and not Path(source).exists():
        return source
    return None


@component
class CorpusLoader:
    """Carga un corpus estilo BEIR y devuelve documentos, consultas y qrels.

    `url` puede ser:
      - Hugging Face: 'https://huggingface.co/datasets/BeIR/nfcorpus' (o 'BeIR/nfcorpus').
        Lee corpus.jsonl.gz y queries.jsonl.gz de ese repo y los qrels de '<repo>-qrels'.
      - Un .zip de BEIR (URL o ruta local) con corpus.jsonl, queries.jsonl y qrels/test.tsv.
    """

    def __init__(self, cache_dir: str = ".cache", qrels_split: str = "test"):
        self.cache_dir = Path(cache_dir)
        self.qrels_split = qrels_split

    # ---- descarga con caché en disco
    def _get(self, url: str) -> bytes:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = self.cache_dir / hashlib.md5(url.encode()).hexdigest()
        if not cached.exists():
            headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.getenv("HF_TOKEN") else {}
            r = requests.get(url, timeout=300, headers=headers)
            r.raise_for_status()
            cached.write_bytes(r.content)
        return cached.read_bytes()

    @staticmethod
    def _jsonl(raw: bytes) -> List[dict]:
        return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]

    @staticmethod
    def _qrels(raw: bytes) -> Dict[str, Dict[str, int]]:
        qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
        for line in raw.decode("utf-8").splitlines()[1:]:          # 1a línea = encabezado
            if line.strip():
                q, d, s = line.split("\t")
                qrels[q][d] = int(s)
        return dict(qrels)

    # ---- fuentes
    def _from_hf(self, repo: str):
        base = "https://huggingface.co/datasets/{}/resolve/main/{}"
        corpus = self._jsonl(gzip.decompress(self._get(base.format(repo, "corpus.jsonl.gz"))))
        queries = self._jsonl(gzip.decompress(self._get(base.format(repo, "queries.jsonl.gz"))))
        qrels = self._qrels(self._get(base.format(f"{repo}-qrels", f"{self.qrels_split}.tsv")))
        return corpus, queries, qrels

    def _from_zip(self, source: str):
        raw = Path(source).read_bytes() if not source.startswith(("http://", "https://")) else self._get(source)
        z = zipfile.ZipFile(io.BytesIO(raw))
        names = z.namelist()

        def find(suffix):
            hits = [n for n in names if n.endswith(suffix)]
            if not hits:
                raise FileNotFoundError(f"No encontré '*{suffix}' dentro del zip. Contenido: {names[:10]}")
            return hits[0]

        qn = next((n for n in names if "qrels" in n and n.endswith(f"{self.qrels_split}.tsv")), None)
        return (self._jsonl(z.read(find("corpus.jsonl"))), self._jsonl(z.read(find("queries.jsonl"))),
                self._qrels(z.read(qn)) if qn else {})

    @component.output_types(documents=List[Document], queries=List[Dict[str, Any]],
                            qrels=Dict[str, Dict[str, int]])
    def run(self, url: str):
        repo = parse_hf_repo(url)
        corpus, queries, qrels = self._from_hf(repo) if repo else self._from_zip(url)
        docs = [Document(id=str(d["_id"]), content=d.get("text", "") or "",
                         meta={"title": d.get("title", "") or ""}) for d in corpus]
        return {"documents": docs, "queries": queries, "qrels": qrels}


# ----------------------------------------------------------------------------- indexación
@component
class IndexBuilder:
    """Construye el índice invertido (TF-IDF + BM25) y lo guarda en disco."""

    def __init__(self, index_dir: str = "artifacts", k1: float = 1.5, b: float = 0.75):
        self.index_dir = Path(index_dir)
        self.k1, self.b = k1, b

    @component.output_types(n_docs=int, vocab_size=int, index_dir=str)
    def run(self, documents: List[Document], source_url: str = ""):
        index = IRIndex.build([d.id for d in documents], [d.meta.get("title", "") for d in documents],
                              [d.content or "" for d in documents], k1=self.k1, b=self.b)
        index.save(self.index_dir)
        (self.index_dir / "corpus.json").write_text(
            json.dumps({"source_url": source_url, "documents": index.n_docs,
                        "vocabulary_size": len(index.vocab)}), encoding="utf-8")
        return {"n_docs": index.n_docs, "vocab_size": len(index.vocab), "index_dir": str(self.index_dir)}


# ----------------------------------------------------------------------------- consulta
@component
class IRRetriever:
    """Recupera con TF-IDF (coseno) o BM25 desde los artefactos ya construidos."""

    def __init__(self, index_dir: str = "artifacts"):
        self.index = IRIndex.load(index_dir)

    @component.output_types(documents=List[Document])
    def run(self, query: str, model: str = "bm25", top_k: int = 10):
        if model not in MODELS:
            raise ValueError(f"model debe ser uno de {MODELS}")
        out = []
        for r in self.index.search(query, model, top_k):
            out.append(Document(id=r["document_id"], content=r["snippet"],
                                meta={"title": r["title"], "rank": r["rank"]}, score=r["score"]))
        return {"documents": out}


# ----------------------------------------------------------------------------- evaluación
def precision_at_k(ranked, rel, k=10):
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / k


def recall_at_k(ranked, rel, k=10):
    total = sum(1 for v in rel.values() if v > 0)
    return sum(1 for d in ranked[:k] if rel.get(d, 0) > 0) / total if total else 0.0


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((v for v in rel.values() if v > 0), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


@component
class RetrievalEvaluator:
    """Corre todas las consultas con juicios (qrels) por cada modelo y promedia P@k, R@k, NDCG@k."""

    def __init__(self, retriever: IRRetriever, k: int = 10):
        self.retriever = retriever
        self.k = k

    @component.output_types(metrics=Dict[str, Dict[str, float]], n_queries=int, n_judgments=int)
    def run(self, queries: List[Dict[str, Any]], qrels: Dict[str, Dict[str, int]]):
        text = {str(q["_id"]): q["text"] for q in queries}
        qids = [q for q in qrels if q in text]
        metrics = {}
        for model in MODELS:
            p, r, n = [], [], []
            for qid in qids:
                ranked = [d.id for d in self.retriever.run(text[qid], model, self.k)["documents"]]
                p.append(precision_at_k(ranked, qrels[qid], self.k))
                r.append(recall_at_k(ranked, qrels[qid], self.k))
                n.append(ndcg_at_k(ranked, qrels[qid], self.k))
            m = len(qids) or 1
            metrics[model] = {f"P@{self.k}": round(sum(p) / m, 4), f"R@{self.k}": round(sum(r) / m, 4),
                              f"NDCG@{self.k}": round(sum(n) / m, 4)}
        return {"metrics": metrics, "n_queries": len(qids),
                "n_judgments": sum(len(qrels[q]) for q in qids)}
