"""Preprocesamiento de texto compartido por el notebook y el servicio web."""
import re
import unicodedata
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(ENGLISH_STOP_WORDS)
_stemmer = PorterStemmer()


@lru_cache(maxsize=None)
def stem(token: str) -> str:
    return _stemmer.stem(token)


def preprocess(text: str) -> list:
    """Normaliza (minúsculas, sin acentos), tokeniza, quita stopwords y aplica stemming."""
    if not text:
        return []
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    tokens = _TOKEN_RE.findall(text)
    return [stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]
