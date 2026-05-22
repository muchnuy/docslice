from __future__ import annotations
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "mimo"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.xiaomimimo.com/v1"
    llm_model: str = "mimo-large"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_dir: str = ".docslice_index"
    chunk_tokens: int = 500
    chunk_overlap: int = 80
    top_k: int = 5

    log_level: str = "INFO"


settings = Settings()
