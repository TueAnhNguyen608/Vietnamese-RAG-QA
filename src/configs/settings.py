from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATA_RAW_PATH: str = "data/raw"
    INDEX_DIR: str = "data/indexed"

    # Extractive QA (PhoBERT)
    PHOBERT_MODEL: str = "vinai/phobert-base"
    PHOBERT_OUTPUT_DIR: str = "./models/phobert-viquad-final"
    MAX_SEQ_LENGTH: int = 256
    DOC_STRIDE: int = 64

    # RAG Retrieval & Reranker
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    TOP_K: int = 5

    # Generative LLM & LoRA
    LLM_MODEL: str = "Qwen/Qwen2.5-3B-Instruct"
    LORA_OUTPUT_DIR: str = "./models/qwen-viquad-lora"

    class Config:
        env_file = ".env"


settings = Settings()