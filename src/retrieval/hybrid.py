import re
import faiss
import numpy as np
from pyvi import ViTokenizer
from rank_bm25 import BM25Okapi


def tokenize_vi(text: str) -> list[str]:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    segmented = ViTokenizer.tokenize(text)
    return segmented.split()


class HybridRetriever:
    """Kết hợp Sparse Search (BM25) + Dense Search (FAISS Inner Product) bằng RRF."""

    def __init__(self, documents: list[str], doc_embeddings: np.ndarray, rrf_k: int = 60):
        self.documents = documents
        self.rrf_k = rrf_k

        # 1. Sparse BM25 Index
        tokenized_corpus = [tokenize_vi(doc) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Dense FAISS Index (vector đã L2-normalized -> IndexFlatIP = Cosine Similarity)
        dim = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(doc_embeddings)

    def search_bm25(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = tokenize_vi(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def search_dense(self, query_embedding: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        q_vec = query_embedding.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(q_vec, top_k)
        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx != -1]

    def search_hybrid(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
        candidate_k: int = 20,
        alpha: float = 0.5,
    ) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion (RRF) gộp điểm hạng từ BM25 và Dense."""
        bm25_hits = self.search_bm25(query, top_k=candidate_k)
        dense_hits = self.search_dense(query_embedding, top_k=candidate_k)

        rrf_scores: dict[int, float] = {}
        for rank, (doc_idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 - alpha) / (self.rrf_k + rank)

        for rank, (doc_idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + alpha / (self.rrf_k + rank)

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return sorted_docs