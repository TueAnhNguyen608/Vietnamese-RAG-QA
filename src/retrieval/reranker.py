import torch
from sentence_transformers import CrossEncoder


class BGEReranker:
    """Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3) tối ưu batch inference trên GPU."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(
            model_name,
            max_length=512,
            device=self.device,
            automodel_args={"torch_dtype": torch.float16} if self.device == "cuda" else {},
        )

    def rerank_batch(
        self,
        queries: list[str],
        candidate_indices_list: list[list[int]],
        documents: list[str],
        top_k: int = 5,
        batch_size: int = 64,
    ) -> list[list[tuple[int, float]]]:
        """Rerank toàn bộ tập truy vấn theo batch lớn để tối đa hóa thông lượng GPU."""
        all_pairs = []
        pair_counts = []

        for q, cand_indices in zip(queries, candidate_indices_list):
            for idx in cand_indices:
                all_pairs.append((q, documents[idx]))
            pair_counts.append(len(cand_indices))

        if not all_pairs:
            return [[] for _ in queries]

        all_scores = self.model.predict(all_pairs, batch_size=batch_size, show_progress_bar=True)

        results = []
        cursor = 0
        for cand_indices, count in zip(candidate_indices_list, pair_counts):
            scores_slice = all_scores[cursor : cursor + count]
            cursor += count
            scored = sorted(
                zip(cand_indices, [float(s) for s in scores_slice]),
                key=lambda x: x[1],
                reverse=True,
            )
            results.append(scored[:top_k])

        return results