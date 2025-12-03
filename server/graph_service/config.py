from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore


class Settings(BaseSettings):
    # LLM Provider Configuration
    llm_provider: str = Field(default='ollama')  # openai, ollama, anthropic, gemini, groq

    # OpenAI / OpenAI-compatible (Ollama, LM Studio, etc.)
    openai_api_key: str = Field(default='ollama')  # Use 'ollama' as placeholder for local models
    openai_base_url: str | None = Field(None)  # e.g., http://localhost:11434/v1 for Ollama
    model_name: str | None = Field(None)  # e.g., llama2:latest for Ollama
    small_model_name: str | None = Field(None)  # Small model for simple tasks
    embedding_model_name: str | None = Field(None)  # e.g., nomic-embed-text for Ollama
    embedding_dim: int = Field(default=1536)  # 768 for nomic-embed-text, 1536 for OpenAI

    # Database Configuration
    db_backend: str = Field(default='neo4j')  # neo4j or falkordb
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str

    # FalkorDB Configuration (optional)
    falkordb_host: str | None = Field(None)
    falkordb_port: int = Field(default=6379)
    falkordb_database: str = Field(default='default_db')

    model_config = SettingsConfigDict(env_file='.env', extra='ignore')


@lru_cache
def get_settings():
    return Settings()  # type: ignore[call-arg]


ZepEnvDep = Annotated[Settings, Depends(get_settings)]
