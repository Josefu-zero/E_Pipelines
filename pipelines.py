"""Los tres pipelines. Cada uno es un grafo de componentes Haystack."""
import config
from haystack import Pipeline

from components import CorpusLoader, IndexBuilder, IRRetriever, RetrievalEvaluator


def build_indexing_pipeline() -> Pipeline:
    """URL -> CorpusLoader -> IndexBuilder -> artifacts/"""
    p = Pipeline()
    p.add_component("loader", CorpusLoader(cache_dir=str(config.CACHE_DIR), qrels_split=config.QRELS_SPLIT))
    p.add_component("builder", IndexBuilder(index_dir=str(config.INDEX_DIR), k1=config.K1, b=config.B))
    p.connect("loader.documents", "builder.documents")
    return p


def build_query_pipeline() -> Pipeline:
    """consulta -> IRRetriever (lee artifacts/)"""
    p = Pipeline()
    p.add_component("retriever", IRRetriever(index_dir=str(config.INDEX_DIR)))
    return p


def build_evaluation_pipeline() -> Pipeline:
    """URL -> CorpusLoader (consultas + qrels) -> RetrievalEvaluator (usa el IRRetriever)"""
    p = Pipeline()
    p.add_component("loader", CorpusLoader(cache_dir=str(config.CACHE_DIR), qrels_split=config.QRELS_SPLIT))
    p.add_component("evaluator", RetrievalEvaluator(IRRetriever(index_dir=str(config.INDEX_DIR))))
    p.connect("loader.queries", "evaluator.queries")
    p.connect("loader.qrels", "evaluator.qrels")
    return p
