"""Prueba de humo: dos corpus BEIR falsos; solo cambia la URL/ruta."""
import json, os, tempfile, zipfile, importlib
from pathlib import Path

def make_zip(path, folder, docs, queries, qrels):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{folder}/corpus.jsonl", "\n".join(json.dumps(d) for d in docs))
        z.writestr(f"{folder}/queries.jsonl", "\n".join(json.dumps(q) for q in queries))
        z.writestr(f"{folder}/qrels/test.tsv", "query-id\tcorpus-id\tscore\n" + "\n".join(f"{a}\t{b}\t{c}" for a, b, c in qrels))

tmp = Path(tempfile.mkdtemp())
make_zip(tmp / "a.zip", "nutri",
    [{"_id": "D1", "title": "Vitamin D", "text": "vitamin d supplements and cancer prevention"},
     {"_id": "D2", "title": "Omega 3", "text": "omega 3 fatty acids reduce depression symptoms"},
     {"_id": "D3", "title": "Sugar", "text": "sugar intake and diabetes risk in adults"}],
    [{"_id": "Q1", "text": "does vitamin d prevent cancer"}, {"_id": "Q2", "text": "omega 3 depression"}],
    [("Q1", "D1", 2), ("Q2", "D2", 1)])
make_zip(tmp / "b.zip", "otra_cosa",
    [{"_id": "x10", "title": "Stocks", "text": "index funds and long term investing returns"},
     {"_id": "x11", "title": "Bonds", "text": "government bonds yield and inflation"}],
    [{"_id": "q9", "text": "index funds investing"}], [("q9", "x10", 1)])

for name in ("a", "b"):
    os.environ["CORPUS_URL"] = str(tmp / f"{name}.zip")
    os.environ["INDEX_DIR"] = str(tmp / f"art_{name}")
    os.environ["CACHE_DIR"] = str(tmp / "cache")
    import config, pipelines; importlib.reload(config); importlib.reload(pipelines)
    out = pipelines.build_indexing_pipeline().run({"loader": {"url": config.CORPUS_URL}, "builder": {"source_url": config.CORPUS_URL}})
    ev = pipelines.build_evaluation_pipeline().run({"loader": {"url": config.CORPUS_URL}})
    q = pipelines.build_query_pipeline().run({"retriever": {"query": "vitamin d cancer" if name == "a" else "index funds", "model": "bm25", "top_k": 2}})
    print(name, out["builder"]["n_docs"], "docs |", ev["evaluator"]["metrics"], "| top1:", q["retriever"]["documents"][0].id)
    assert ev["evaluator"]["metrics"]["bm25"]["R@10"] == 1.0

# servicio web sobre el último índice
from fastapi.testclient import TestClient
import app as app_mod; importlib.reload(app_mod)
c = TestClient(app_mod.app)
print(c.get("/health").json())
r = c.post("/search", json={"query": "index funds", "model": "tfidf", "top_k": 3}); print(r.status_code, [x["document_id"] for x in r.json()["results"]])
print(c.post("/search", json={"query": "  ", "model": "bm25"}).status_code, c.post("/search", json={"query": "x", "model": "foo"}).status_code)
print("OK")
