import json
import os
import faiss
import numpy as np
from src.configs.settings import settings
from src.embedding.embedder import BGEEmbedder


def build_and_save_index(splits: tuple[str, ...] = ("validation", "test")):
    all_contexts = []
    for split in splits:
        file_path = os.path.join(settings.DATA_RAW_PATH, f"{split}.json")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            all_contexts.extend(item["context"] for item in data if item.get("context"))

    unique_contexts = list(dict.fromkeys(all_contexts))
    print(f"Tổng số đoạn văn duy nhất cần lập chỉ mục: {len(unique_contexts)}")

    embedder = BGEEmbedder(settings.EMBEDDING_MODEL)
    doc_embeddings = embedder.encode_documents(unique_contexts, batch_size=32)

    os.makedirs(settings.INDEX_DIR, exist_ok=True)

    dim = doc_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(doc_embeddings)
    faiss.write_index(index, os.path.join(settings.INDEX_DIR, "viquad.faiss"))

    np.save(os.path.join(settings.INDEX_DIR, "doc_embeddings.npy"), doc_embeddings)
    with open(os.path.join(settings.INDEX_DIR, "documents.json"), "w", encoding="utf-8") as f:
        json.dump(unique_contexts, f, ensure_ascii=False, indent=2)

    print(f"Đã lưu thành công FAISS Index & Knowledge Base tại: {settings.INDEX_DIR}")


if __name__ == "__main__":
    build_and_save_index()