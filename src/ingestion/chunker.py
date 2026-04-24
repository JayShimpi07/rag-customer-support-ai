"""
Document Chunker
==================
Splits loaded documents into semantically coherent chunks
using RecursiveCharacterTextSplitter for optimal retrieval.
"""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings
from src.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """
    Chunks documents using recursive character-based splitting.

    Strategy: RecursiveCharacterTextSplitter splits by the hierarchy
    ["\n\n", "\n", " ", ""] to preserve paragraph and sentence boundaries
    before falling back to character-level splitting.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        logger.info(
            f"DocumentChunker initialized | "
            f"chunk_size={self.chunk_size}, overlap={self.chunk_overlap}"
        )

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split a list of documents into chunks.

        Args:
            documents: List of LangChain Document objects.

        Returns:
            List of chunked Document objects with enriched metadata.
        """
        if not documents:
            logger.warning("No documents provided for chunking")
            return []

        logger.info(f"Chunking {len(documents)} document pages...")

        chunks = self.splitter.split_documents(documents)

        # Enrich chunk metadata
        for i, chunk in enumerate(chunks):
            chunk_id = self._generate_chunk_id(chunk.page_content, i)
            chunk.metadata.update({
                "chunk_id": chunk_id,
                "chunk_index": i,
                "chunk_size": len(chunk.page_content),
            })

        logger.info(
            f"Created {len(chunks)} chunks from {len(documents)} pages | "
            f"avg_size={sum(len(c.page_content) for c in chunks) // max(len(chunks), 1)} chars"
        )
        return chunks

    def chunk_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """
        Split raw text into chunks.

        Args:
            text: Raw text content to split.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of chunked Document objects.
        """
        if not text.strip():
            return []

        doc = Document(page_content=text, metadata=metadata or {})
        return self.chunk_documents([doc])

    @staticmethod
    def _generate_chunk_id(content: str, index: int) -> str:
        """Generate a deterministic chunk ID."""
        hash_input = f"{content[:100]}:{index}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
