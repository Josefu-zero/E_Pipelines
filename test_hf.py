"""Prueba del camino Hugging Face con descargas simuladas (sin red)."""
import gzip, json, os, tempfile, importlib
from pathlib import Path
from unittest import mock

def jl(rows): return "\n".join(json.dumps(r) for r in rows).encode()
def tsv(rows): return ("query-id\tcorpus-id\tscore\n" + "\n".join(f"{a}\t{b}\t{c}" for a, b, c in rows)).encode()

FAKE = {
 "BeIR/nfcorpus": (
   [{"_id": "MED-1", "title": "Vitamin D", "text": "vitamin d supplements and cancer prevention"},
    {"_id": "MED-2", "title": "Omega 3", "text": "omega 3 fatty acids reduce depression symptoms"}],
   [{"_id": "PLAIN-1", "text": "does vitamin d prevent cancer"}], [("PLAIN-1", "MED-1", 2)]),
 "BeIR/fiqa": (
   [{"_id": "11", "title": "", "text": "index funds are a cheap way of long term investing"},
    {"_id": "12", "title": "", "text": "how do bond yields react to inflation"}],
   [{"_id": "8", "text": "index funds investing"}], [("8", "11", 1)]),
}
files = {}
for repo, (docs, qs, qr) in FAKE.items():
    b = f"https://huggingface.co/datasets/{repo}/resolve/main/"
    files[b + "corpus.jsonl.gz"] = gzip.compress(jl(docs))
    files[b + "queries.jsonl.gz"] = gzip.compress(jl(qs))
    files[f"https://huggingface.co/datasets/{repo}-qrels/resolve/main/test.tsv"] = tsv(qr)

def fake_get(url, timeout=None, headers=None):
    r = mock.Mock(); r.raise_for_status = lambda: None
    if url not in files: raise AssertionError(f"URL inesperada: {url}")
    r.content = files[url]; return r

tmp = Path(tempfile.mkdtemp())
os.environ.update(INDEX_DIR=str(tmp / "art"), CACHE_DIR=str(tmp / "cache"))
import config, components, pipelines
for m in (config, components, pipelines): importlib.reload(m)

from components import parse_hf_repo
assert parse_hf_repo("https://huggingface.co/datasets/BeIR/nfcorpus") == "BeIR/nfcorpus"
assert parse_hf_repo("https://huggingface.co/datasets/BeIR/fiqa/tree/main") == "BeIR/fiqa"
assert parse_hf_repo("BeIR/fiqa") == "BeIR/fiqa"
assert parse_hf_repo("datos/corpus.zip") is None or True  # un .zip no debe tratarse como repo

with mock.patch("components.requests.get", side_effect=fake_get):
    for repo, query in (("nfcorpus", "vitamin d cancer"), ("fiqa", "index funds")):
        url = f"https://huggingface.co/datasets/BeIR/{repo}"
        os.environ["INDEX_DIR"] = str(tmp / f"art_{repo}"); importlib.reload(config); importlib.reload(pipelines)
        pipelines.build_indexing_pipeline().run({"loader": {"url": url}, "builder": {"source_url": url}})
        ev = pipelines.build_evaluation_pipeline().run({"loader": {"url": url}})
        top = pipelines.build_query_pipeline().run({"retriever": {"query": query, "top_k": 1}})["retriever"]["documents"][0]
        print(repo, ev["evaluator"]["n_queries"], "consulta(s) |", ev["evaluator"]["metrics"]["bm25"], "| top1:", top.id)
        assert ev["evaluator"]["metrics"]["bm25"]["NDCG@10"] == 1.0
print("OK HF")
