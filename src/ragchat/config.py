from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from ragchat.constants import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K,
    DEFAULT_RERANK_TOP_N,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    chroma_persist_dir: Path = Field(default=Path(DEFAULT_CHROMA_DIR), validation_alias="CHROMA_PERSIST_DIR")
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, validation_alias="EMBEDDING_MODEL")
    llm_model: str = Field(default=DEFAULT_LLM_MODEL, validation_alias="LLM_MODEL")
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, validation_alias="CHUNK_SIZE", ge=100, le=4000)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, validation_alias="CHUNK_OVERLAP", ge=0, le=500)
    top_k: int = Field(default=DEFAULT_TOP_K, validation_alias="TOP_K", ge=1, le=20)
    rerank_top_n: int = Field(default=DEFAULT_RERANK_TOP_N, validation_alias="RERANK_TOP_N", ge=1, le=10)
    ollama_base_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")


settings = Settings()