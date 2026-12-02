"""Índice invertido + modelos TF-IDF (coseno) y BM25. Compartido por notebook y servicio."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ir_text import preprocess

MODELS = ("bm25", "tfidf")


class IRIndex:
    def __init__(self, vocab, doc_ids, titles, snippets, idf_tfidf, w_tfidf, w_bm25,
                 doc_len, k1=1.5, b=0.75):
        self.vocab = vocab                  # término -> id de columna
        self.doc_ids = doc_ids              # posición -> identificador ORIGINAL del documento
        self.titles = titles
        self.snippets = snippets
        self.idf_tfidf = idf_tfidf
        self.w_tfidf = w_tfidf              # CSC: columna = lista de postings (doc, peso)
        self.w_bm25 = w_bm25                # CSC: columna = lista de postings (doc, peso)
        self.doc_len = doc_len
        self.k1, self.b = k1, b
        self.n_docs = len(doc_ids)

    # ------------------------------------------------------------------ construcción
    @classmethod
    def build(cls, doc_ids, titles, texts, k1=1.5, b=0.75, snippet_chars=300):
        assert len(set(doc_ids)) == len(doc_ids), "Hay document_id duplicados"
        vocab, rows, cols, vals = {}, [], [], []
        for i, (title, text) in enumerate(zip(titles, texts)):
            counts = Counter(preprocess(f"{title} {text}"))
            for term, tf in counts.items():
                j = vocab.setdefault(term, len(vocab))
                rows.append(i); cols.append(j); vals.append(tf)
        n, v = len(doc_ids), len(vocab)
        tf = sp.csr_matrix((vals, (rows, cols)), shape=(n, v), dtype=np.float64)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.tocsc().indptr).astype(np.float64)

        # --- TF-IDF: tf sublineal (1+ln tf) * idf (ln N/df), vector de documento normalizado L2
        idf_tfidf = np.log(n / df)
        w = tf.copy()
        w.data = 1.0 + np.log(w.data)
        w = w.multiply(idf_tfidf).tocsr()
        norms = np.sqrt(np.asarray(w.multiply(w).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        w_tfidf = sp.diags(1.0 / norms).dot(w).tocsc()

        # --- BM25 (idf estilo Lucene, siempre >= 0), peso precalculado por (doc, término)
        idf_bm25 = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        avgdl = doc_len.mean()
        coo = tf.tocoo()
        denom = coo.data + k1 * (1.0 - b + b * doc_len[coo.row] / avgdl)
        data = idf_bm25[coo.col] * coo.data * (k1 + 1.0) / denom
        w_bm25 = sp.csr_matrix((data, (coo.row, coo.col)), shape=(n, v)).tocsc()

        snippets = [(" ".join(t.split())[:snippet_chars]) for t in texts]
        return cls(vocab, list(doc_ids), list(titles), snippets, idf_tfidf, w_tfidf, w_bm25,
                   doc_len, k1, b)

    # ------------------------------------------------------------------ búsqueda
    def _scores(self, query, model):
        counts = Counter(t for t in preprocess(query) if t in self.vocab)
        if not counts:
            return None
        cols = np.array([self.vocab[t] for t in counts])
        if model == "bm25":
            qw = np.ones(len(cols))                      # cada término único de la consulta cuenta una vez
            m = self.w_bm25
        elif model == "tfidf":
            qtf = np.array(list(counts.values()), dtype=np.float64)
            qw = (1.0 + np.log(qtf)) * self.idf_tfidf[cols]
            norm = np.linalg.norm(qw)
            if norm == 0:
                return None
            qw = qw / norm                               # coseno = producto punto (ambos normalizados)
            m = self.w_tfidf
        else:
            raise ValueError(f"modelo no soportado: {model!r}")
        return np.asarray(m[:, cols].dot(qw)).ravel()

    def rank(self, query, model="bm25", top_k=10):
        """Devuelve [(document_id, score), ...] ordenado de mayor a menor, sin duplicados."""
        scores = self._scores(query, model)
        if scores is None:
            return []
        cand = np.flatnonzero(scores > 0)
        order = np.lexsort((cand, -scores[cand]))[:top_k]   # desempate estable por posición
        return [(self.doc_ids[cand[i]], float(scores[cand[i]])) for i in order]

    def search(self, query, model="bm25", top_k=10):
        pos = {d: i for i, d in enumerate(self.doc_ids)} if not hasattr(self, "_pos") else self._pos
        self._pos = pos
        out = []
        for r, (doc_id, score) in enumerate(self.rank(query, model, top_k), start=1):
            i = pos[doc_id]
            out.append({"rank": r, "document_id": doc_id, "score": round(score, 6),
                        "title": self.titles[i], "snippet": self.snippets[i]})
        return out

    def postings(self, term):
        """Lista de postings (doc_id, tf-BM25-peso) de un término ya preprocesado."""
        j = self.vocab.get(term)
        if j is None:
            return []
        col = self.w_bm25[:, j]
        return [(self.doc_ids[i], float(w)) for i, w in zip(col.indices, col.data)]

    # ------------------------------------------------------------------ persistencia
    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "w_tfidf.npz", self.w_tfidf)
        sp.save_npz(d / "w_bm25.npz", self.w_bm25)
        np.savez_compressed(d / "arrays.npz", idf_tfidf=self.idf_tfidf, doc_len=self.doc_len)
        meta = {"vocab": self.vocab, "doc_ids": self.doc_ids, "titles": self.titles,
                "snippets": self.snippets, "k1": self.k1, "b": self.b}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        arr = np.load(d / "arrays.npz")
        return cls(meta["vocab"], meta["doc_ids"], meta["titles"], meta["snippets"],
                   arr["idf_tfidf"], sp.load_npz(d / "w_tfidf.npz").tocsc(),
                   sp.load_npz(d / "w_bm25.npz").tocsc(), arr["doc_len"], meta["k1"], meta["b"])
