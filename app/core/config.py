"""
Central configuration for DocMind.
All values are loaded from environment variables / .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM providers
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Vector DB
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "docmind_chunks"
    qdrant_local_path: str = "./data/qdrant_local"

    # Reranking
    cohere_api_key: str = ""

    # Web search fallback
    tavily_api_key: str = ""

    # Observability
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "docmind-rag"

    # App tuning
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_top_k: int = 5
    retriever_top_k: int = 15
    chunk_size: int = 800
    chunk_overlap: int = 120


settings = Settings()
