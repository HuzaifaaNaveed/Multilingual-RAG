from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional

class Settings(BaseSettings):
    # API — optional so ingest.py and embed.py can run without it
    openrouter_api_key: Optional[str] = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    model: str = "google/gemma-4-31b-it:free"
    max_tokens: int = 512
    temperature: float = 0.1

    # Retrieval
    top_k: int = 5
    min_relevance_english: float = 0.35
    min_relevance_urdu: float = 0.30
    min_relevance_roman_urdu: float = 0.20
    min_relevance_unknown: float = 0.30

    # Embedding
    embedding_model: str = "BAAI/bge-m3" 
    collection_name: str = "urdu_english_rag"
    vector_store_dir: Path = Path("vector_store")

    # Hybrid search
    bm25_weight: float = 0.20    # 30% BM25, 70% dense — tune this later if needed
    dense_weight: float = 0.80

    # Ingestion
    chunk_size: int = 500
    chunk_overlap: int = 100
    docs_dir: Path = Path("docs")
    chunks_file: Path = Path("chunks.json")

    class Config:
        env_file = Path(__file__).parent / ".env"
        env_file_encoding = "utf-8"

@lru_cache
def get_settings() -> Settings:
    return Settings()