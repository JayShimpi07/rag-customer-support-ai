"""
Configuration Module
=====================
Type-safe, validated configuration management using Pydantic Settings.
Loads from environment variables and .env file with sensible defaults.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration with validation and defaults."""

    # ── LLM ───────────────────────────────────────────────
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key for LLM generation",
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model identifier",
    )
    llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="LLM sampling temperature",
    )
    llm_max_tokens: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Maximum tokens in LLM response",
    )

    # ── Embeddings ────────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformer model for embeddings",
    )

    # ── ChromaDB ──────────────────────────────────────────
    chroma_db_path: str = Field(
        default="./chroma_db",
        description="Path to persistent ChromaDB storage",
    )
    chroma_collection_name: str = Field(
        default="customer_support_kb",
        description="ChromaDB collection name",
    )

    # ── Document Processing ───────────────────────────────
    knowledge_base_path: str = Field(
        default="./data/knowledge_base",
        description="Path to PDF knowledge base directory",
    )
    chunk_size: int = Field(
        default=1000,
        ge=100,
        le=4000,
        description="Chunk size in characters",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=1000,
        description="Overlap between adjacent chunks",
    )

    # ── Retrieval ─────────────────────────────────────────
    top_k_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve",
    )
    similarity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for relevance",
    )

    # ── HITL ──────────────────────────────────────────────
    hitl_confidence_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for HITL escalation",
    )
    hitl_enabled: bool = Field(
        default=True,
        description="Enable/disable HITL escalation",
    )

    # ── API ───────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", description="API server host")
    api_port: int = Field(default=8000, ge=1, le=65535, description="API server port")

    # ── Logging ───────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level",
    )

    # ── Validators ────────────────────────────────────────
    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_less_than_size(cls, v: int, info) -> int:
        """Ensure chunk overlap is less than chunk size."""
        chunk_size = info.data.get("chunk_size", 1000)
        if v >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({v}) must be less than chunk_size ({chunk_size})"
            )
        return v

    @field_validator("chroma_db_path", "knowledge_base_path")
    @classmethod
    def ensure_path_exists(cls, v: str) -> str:
        """Create directory if it doesn't exist."""
        Path(v).mkdir(parents=True, exist_ok=True)
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


# ── Singleton ─────────────────────────────────────────────
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create the singleton Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
