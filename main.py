"""CLI:  python main.py index | eval | search "consulta" [--model bm25|tfidf] [--top-k 5]"""
import argparse
import json

import config
import pipelines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "eval", "search"])
    ap.add_argument("query", nargs="?")
    ap.add_argument("--url", default=config.CORPUS_URL, help="URL de Hugging Face (o zip BEIR) que sobrescribe CORPUS_URL")
    ap.add_argument("--model", default="bm25")
    ap.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args()

    if a.cmd == "index":
        out = pipelines.build_indexing_pipeline().run(
            {"loader": {"url": a.url}, "builder": {"source_url": a.url}})
        print(json.dumps(out["builder"], indent=2))
    elif a.cmd == "eval":
        meta_file = config.INDEX_DIR / "corpus.json"
        built_from = json.loads(meta_file.read_text())["source_url"] if meta_file.exists() else None
        if built_from != a.url:
            print(f"AVISO: artifacts/ se construyó desde {built_from!r}, pero evalúas {a.url!r}. "
                  "Corre 'python main.py index' primero.")
        out = pipelines.build_evaluation_pipeline().run({"loader": {"url": a.url}})
        print(f"Consultas evaluadas: {out['evaluator']['n_queries']}")
        print(f"Documentos indexados: {json.loads(meta_file.read_text())['documents']}"
              f" | vocabulario: {json.loads(meta_file.read_text())['vocabulary_size']}")
        print(json.dumps(out["evaluator"]["metrics"], indent=2))
    else:
        out = pipelines.build_query_pipeline().run(
            {"retriever": {"query": a.query, "model": a.model, "top_k": a.top_k}})
        for d in out["retriever"]["documents"]:
            print(f"{d.meta['rank']:>2}  {d.id:<12} {d.score:.4f}  {d.meta['title'][:70]}")


if __name__ == "__main__":
    main()
