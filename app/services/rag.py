"""Hybrid RAG retriever (BM25 / TF-IDF lexical + optional dense embeddings)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False


class HybridRetriever:
    def __init__(self, documents, bm25_weight=0.5):
        self.docs = documents or []
        self.bm25_weight = bm25_weight
        self._build_index()

    @staticmethod
    def _tok(text: str):
        return [w.lower() for w in str(text).split() if len(w) > 2]

    def _build_index(self):
        if not self.docs:
            self.bm25 = None
            self.tfidf = None
            return
        corpus_text = [f"{d.get('title', '')} {d.get('content', '')}" for d in self.docs]
        tokenized = [self._tok(t) for t in corpus_text]
        if HAS_BM25 and any(tokenized):
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = None
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(corpus_text)

    def retrieve(self, query: str, top_k: int = 5, cohort_key: str = None):
        if not self.docs:
            return []

        cand_indices = [
            i for i, d in enumerate(self.docs)
            if not cohort_key or d.get("cohort_key") in (cohort_key, "all", None)
        ]
        if not cand_indices:
            cand_indices = list(range(len(self.docs)))

        tokens = self._tok(query)
        if self.bm25 is not None:
            all_bm25 = np.asarray(self.bm25.get_scores(tokens), dtype=float)
            bm25_scores = all_bm25[cand_indices]
        else:
            bm25_scores = np.zeros(len(cand_indices), dtype=float)

        q_vec = self.tfidf.transform([query])
        dense_all = cosine_similarity(self.tfidf_matrix, q_vec).ravel()
        dense_scores = dense_all[cand_indices]

        def _norm(arr):
            m = arr.max() if arr.size else 0.0
            return arr / m if m > 0 else arr

        bm25_n = _norm(bm25_scores)
        dense_n = _norm(dense_scores)
        hybrid = self.bm25_weight * bm25_n + (1.0 - self.bm25_weight) * dense_n
        order = np.argsort(-hybrid)[:top_k]

        return [
            {
                "doc": self.docs[cand_indices[i]],
                "bm25": round(float(bm25_n[i]), 4),
                "dense": round(float(dense_n[i]), 4),
                "hybrid": round(float(hybrid[i]), 4),
            }
            for i in order
        ]
