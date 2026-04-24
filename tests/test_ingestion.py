"""
Tests for the ingestion pipeline (loader + chunker).
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.chunker import DocumentChunker


class TestDocumentChunker:
    """Tests for the DocumentChunker class."""

    def setup_method(self):
        """Set up test fixtures."""
        # Mock settings to avoid .env dependency
        with patch("src.ingestion.chunker.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                chunk_size=200,
                chunk_overlap=50,
            )
            self.chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)

    def test_chunk_text_basic(self):
        """Test basic text chunking."""
        text = "Hello world. " * 100  # ~1300 chars
        chunks = self.chunker.chunk_text(text)

        assert len(chunks) > 1, "Long text should produce multiple chunks"
        for chunk in chunks:
            assert len(chunk.page_content) <= 200 + 10  # Allow small overflow
            assert "chunk_id" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_chunk_empty_text(self):
        """Test chunking empty text returns empty list."""
        chunks = self.chunker.chunk_text("")
        assert chunks == []

    def test_chunk_whitespace_text(self):
        """Test chunking whitespace-only text returns empty list."""
        chunks = self.chunker.chunk_text("   \n\n  ")
        assert chunks == []

    def test_chunk_short_text(self):
        """Test short text produces single chunk."""
        chunks = self.chunker.chunk_text("Short text.")
        assert len(chunks) == 1
        assert chunks[0].page_content.strip() == "Short text."

    def test_chunk_metadata_preservation(self):
        """Test that provided metadata is preserved in chunks."""
        metadata = {"source": "test.pdf", "page": 1}
        chunks = self.chunker.chunk_text("Some text content here.", metadata=metadata)

        assert len(chunks) >= 1
        assert chunks[0].metadata["source"] == "test.pdf"
        assert chunks[0].metadata["page"] == 1

    def test_chunk_documents_empty_list(self):
        """Test chunking empty document list."""
        chunks = self.chunker.chunk_documents([])
        assert chunks == []

    def test_chunk_ids_are_unique(self):
        """Test that generated chunk IDs are unique."""
        text = "This is a test sentence. " * 50
        chunks = self.chunker.chunk_text(text)

        chunk_ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be unique"


class TestDocumentLoader:
    """Tests for the DocumentLoader class."""

    def test_unsupported_extension(self):
        """Test that non-PDF files raise ValueError."""
        from src.ingestion.loader import DocumentLoader

        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file type"):
            loader.load_pdf("test.txt")

    def test_file_not_found(self):
        """Test that missing files raise FileNotFoundError."""
        from src.ingestion.loader import DocumentLoader

        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_pdf("nonexistent.pdf")

    def test_generate_doc_id_deterministic(self):
        """Test that doc ID generation is deterministic."""
        from src.ingestion.loader import DocumentLoader

        # Create a temp file to test
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"test content")
            temp_path = Path(f.name)

        try:
            id1 = DocumentLoader._generate_doc_id(temp_path)
            id2 = DocumentLoader._generate_doc_id(temp_path)
            assert id1 == id2, "Same file should produce same ID"
            assert len(id1) == 12, "Doc ID should be 12 chars"
        finally:
            os.unlink(temp_path)
