"""
ChromaDB Vector Store
=======================
Manages persistent vector storage using ChromaDB.
Handles document insertion, similarity search, and collection management.
"""

from typing import Any

import chromadb

from src.config import get_settings
from src.embeddings.embedding_service import EmbeddingService
from src.logger import get_logger

logger = get_logger(__name__)


class ChromaVectorStore:
    """
    Persistent vector store backed by ChromaDB.

    Stores document chunks with their embeddings for semantic search.
    Data persists to disk and survives process restarts.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        persist_path: str | None = None,
        collection_name: str | None = None,
    ):
        settings = get_settings()
        self.persist_path = persist_path or settings.chroma_db_path
        self.collection_name = collection_name or settings.chroma_collection_name

        # Initialize embedding service
        self.embedding_service = embedding_service or EmbeddingService()

        # Initialize ChromaDB persistent client
        logger.info(f"Connecting to ChromaDB | path={self.persist_path}")
        self._client = chromadb.PersistentClient(path=self.persist_path)

        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )

        logger.info(
            f"ChromaDB ready | collection={self.collection_name}, "
            f"documents={self._collection.count()}"
        )

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> int:
        """
        Add documents to the vector store.

        Args:
            texts: List of text content to embed and store.
            metadatas: Optional metadata for each document.
            ids: Optional unique IDs; auto-generated if not provided.

        Returns:
            Number of documents added.
        """
        if not texts:
            logger.warning("No documents to add")
            return 0

        # Generate IDs if not provided
        if ids is None:
            import hashlib
            ids = [
                hashlib.md5(f"{t[:100]}:{i}".encode()).hexdigest()[:16]
                for i, t in enumerate(texts)
            ]

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} documents...")
        embeddings = self.embedding_service.embed_documents(texts)

        # Ensure metadatas
        if metadatas is None:
            metadatas = [{}] * len(texts)

        # Sanitize metadata — ChromaDB only supports str, int, float, bool
        sanitized_metadatas = []
        for meta in metadatas:
            sanitized = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    sanitized[k] = v
                else:
                    sanitized[k] = str(v)
            sanitized_metadatas.append(sanitized)

        # Upsert in batches to handle large datasets
        batch_size = 100
        total_added = 0

        for i in range(0, len(texts), batch_size):
            batch_end = min(i + batch_size, len(texts))
            self._collection.upsert(
                ids=ids[i:batch_end],
                documents=texts[i:batch_end],
                embeddings=embeddings[i:batch_end],
                metadatas=sanitized_metadatas[i:batch_end],
            )
            total_added += batch_end - i
            logger.debug(f"Upserted batch {i // batch_size + 1}: {batch_end - i} documents")

        logger.info(
            f"Added {total_added} documents to collection '{self.collection_name}' | "
            f"total={self._collection.count()}"
        )
        return total_added

    def similarity_search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Perform similarity search against stored documents.

        Args:
            query: Search query text.
            top_k: Number of results to return.

        Returns:
            List of dicts with 'content', 'score', 'metadata' keys,
            sorted by relevance (highest score first).
        """
        settings = get_settings()
        top_k = top_k or settings.top_k_results

        if not query.strip():
            return []

        # Embed the query
        query_embedding = self.embedding_service.embed_query(query)

        # Query ChromaDB
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        # Transform results — ChromaDB returns cosine distance, convert to similarity
        search_results = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Cosine distance → similarity: similarity = 1 - distance
                similarity = max(0.0, 1.0 - distance)
                search_results.append({
                    "content": doc,
                    "score": round(similarity, 4),
                    "metadata": meta or {},
                })

        logger.info(
            f"Search results: {len(search_results)} chunks | "
            f"top_score={search_results[0]['score'] if search_results else 'N/A'}"
        )
        return search_results

    def get_collection_stats(self) -> dict[str, Any]:
        """Get statistics about the current collection."""
        count = self._collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "persist_path": self.persist_path,
        }

    def delete_collection(self) -> None:
        """Delete the entire collection. Use with caution."""
        logger.warning(f"Deleting collection: {self.collection_name}")
        self._client.delete_collection(self.collection_name)
        # Re-create empty collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection deleted and re-created empty")
