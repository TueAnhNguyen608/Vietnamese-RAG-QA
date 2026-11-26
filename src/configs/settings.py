import json
import os
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATA_RAW_PATH: str = "data/raw"
    DATA_DIR: str = "data"
    INDEX_DIR: str = "data/indexed"
    RESULTS_DIR: str = "results"

    # Extractive QA (PhoBERT)
    PHOBERT_MODEL: str = "vinai/phobert-base"
    PHOBERT_OUTPUT_DIR: str = "./models/phobert-viquad-final"
    PHOBERT_THRESHOLD: float = -0.25
    MAX_SEQ_LENGTH: int = 256
    DOC_STRIDE: int = 64

    # RAG Retrieval & Reranker
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    TOP_K: int = 5

    # Generative LLM & LoRA
    LLM_MODEL: str = "Qwen/Qwen2.5-3B-Instruct"
    LORA_OUTPUT_DIR: str = "./models/qwen-viquad-lora"

    def get_phobert_threshold(self) -> float:
        """Tự động đọc threshold tối ưu từ file eval validation nếu có, fallback về PHOBERT_THRESHOLD."""
        val_eval_path = os.path.join(self.RESULTS_DIR, "phobert_eval_validation.json")
        if os.path.exists(val_eval_path):
            try:
                with open(val_eval_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "threshold" in data:
                    return float(data["threshold"])
            except Exception:
                pass
        return self.PHOBERT_THRESHOLD

    class Config:
        env_file = ".env"


settings = Settings()