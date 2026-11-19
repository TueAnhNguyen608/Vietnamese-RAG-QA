import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class BGEEmbedder:
    """Wrapper cho BAAI/bge-m3 tạo vector chuẩn hóa L2 cho FAISS Cosine Similarity."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = 512

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        embeddings = self.model.encode(
            queries,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")