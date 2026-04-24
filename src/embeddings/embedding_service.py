"""
Embedding Service
===================
Generates vector embeddings using sentence-transformers.
Runs locally — no API key required for embeddings.
"""

from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    Generates text embeddings using a sentence-transformer model.

    Default model: all-MiniLM-L6-v2 (384 dimensions, fast inference).
    Runs entirely on local CPU/GPU — no external API calls.
    """

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model

        logger.info(f"Loading embedding model: {self.model_name}...")
        self._model = SentenceTransformer(self.model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded | dim={self.dimension}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a batch of documents.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        logger.debug(f"Embedding {len(texts)} documents...")

        try:
            embeddings = self._model.encode(
                texts,
                show_progress_bar=len(texts) > 50,
                batch_size=32,
                normalize_embeddings=True,
            )
            result = [emb.tolist() for emb in embeddings]
            logger.debug(f"Generated {len(result)} embeddings | dim={len(result[0])}")
            return result

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise

    def embed_query(self, text: str) -> list[float]:
        """
        Generate embedding for a single query.

        Args:
            text: Query text to embed.

        Returns:
            Embedding vector.
        """
        if not text.strip():
            raise ValueError("Cannot embed empty query")

        result = self._model.encode(
            text,
            normalize_embeddings=True,
        )
        return result.tolist()
