from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    DATA_RAW_PATH: str = "data/raw"
    PHOBERT_MODEL: str = "vinai/phobert-base"
    MAX_SEQ_LENGTH: int = 256
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    TOP_K: int = 5
    
    class Config:
        env_file = ".env"

settings = Settings()