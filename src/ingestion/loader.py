"""
Document Loader
=================
Handles loading PDF documents from the knowledge base directory.
Supports single-file and batch loading with metadata extraction.
"""

import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """
    Loads PDF documents from the file system.

    Supports loading individual PDFs or scanning an entire directory.
    Extracts page-level content with source metadata.
    """

    SUPPORTED_EXTENSIONS = {".pdf"}

    def __init__(self, knowledge_base_path: str = "./data/knowledge_base"):
        self.knowledge_base_path = Path(knowledge_base_path)
        self.knowledge_base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"DocumentLoader initialized | path={self.knowledge_base_path}")

    def load_pdf(self, file_path: str | Path) -> list[Document]:
        """
        Load a single PDF file and return LangChain Document objects.

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of Document objects (one per page).

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file is not a PDF.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {file_path.suffix}. Supported: {self.SUPPORTED_EXTENSIONS}")

        logger.info(f"Loading PDF: {file_path.name}")

        try:
            loader = PyPDFLoader(str(file_path))
            documents = loader.load()

            # Enrich metadata
            doc_id = self._generate_doc_id(file_path)
            for i, doc in enumerate(documents):
                doc.metadata.update({
                    "doc_id": doc_id,
                    "filename": file_path.name,
                    "file_path": str(file_path),
                    "page_number": i + 1,
                    "total_pages": len(documents),
                })

            logger.info(f"Loaded {len(documents)} pages from {file_path.name}")
            return documents

        except Exception as e:
            logger.error(f"Failed to load PDF {file_path.name}: {e}")
            raise

    def load_directory(self) -> list[Document]:
        """
        Load all PDF files from the knowledge base directory.

        Returns:
            Combined list of Document objects from all PDFs.
        """
        pdf_files = sorted(self.knowledge_base_path.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {self.knowledge_base_path}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files in {self.knowledge_base_path}")

        all_documents: list[Document] = []
        for pdf_file in pdf_files:
            try:
                docs = self.load_pdf(pdf_file)
                all_documents.extend(docs)
            except Exception as e:
                logger.error(f"Skipping {pdf_file.name} due to error: {e}")
                continue

        logger.info(f"Total documents loaded: {len(all_documents)} pages from {len(pdf_files)} files")
        return all_documents

    @staticmethod
    def _generate_doc_id(file_path: Path) -> str:
        """Generate a deterministic document ID from the file path and name."""
        content = f"{file_path.name}:{file_path.stat().st_size}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
