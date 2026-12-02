"""Configuración única. Para cambiar de corpus SOLO se cambia CORPUS_URL (o la variable de entorno)."""
import os
from pathlib import Path

# URL del dataset en Hugging Face (formato BEIR: corpus + queries, y qrels en '<repo>-qrels').
# Tambien acepta 'BeIR/nfcorpus', un .zip de BEIR (URL o ruta local).
CORPUS_URL = os.getenv("CORPUS_URL", "https://huggingface.co/datasets/BeIR/nfcorpus")
QRELS_SPLIT = os.getenv("QRELS_SPLIT", "test")
INDEX_DIR = Path(os.getenv("INDEX_DIR", "artifacts"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache"))
K1 = float(os.getenv("BM25_K1", "1.5"))
B = float(os.getenv("BM25_B", "0.75"))
