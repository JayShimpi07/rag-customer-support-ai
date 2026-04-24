#!/usr/bin/env python3
"""
RAG Customer Support Assistant — CLI Entry Point
===================================================
Usage:
    python main.py ingest              # Ingest PDFs from knowledge base
    python main.py query               # Interactive query mode
    python main.py serve               # Start FastAPI server
    python main.py serve --port 9000   # Start on custom port
"""

import argparse
import sys
import time
import uuid

from src.config import get_settings
from src.logger import get_logger, setup_logging

logger = get_logger(__name__)

# ── ASCII Banner ──────────────────────────────────────────

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██████╗  █████╗  ██████╗     ██████╗ ██████╗ ████████╗     ║
║   ██╔══██╗██╔══██╗██╔════╝     ██╔══██╗██╔═══██╗╚══██╔══╝   ║
║   ██████╔╝███████║██║  ███╗    ██████╔╝██║   ██║   ██║       ║
║   ██╔══██╗██╔══██║██║   ██║    ██╔══██╗██║   ██║   ██║       ║
║   ██║  ██║██║  ██║╚██████╔╝    ██████╔╝╚██████╔╝   ██║       ║
║   ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝    ╚═════╝  ╚═════╝    ╚═╝      ║
║                                                              ║
║   Customer Support Assistant                                 ║
║   LangGraph · ChromaDB · Human-in-the-Loop                   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest PDF documents from the knowledge base directory."""
    from src.ingestion.chunker import DocumentChunker
    from src.ingestion.loader import DocumentLoader
    from src.vectorstore.chroma_store import ChromaVectorStore

    settings = get_settings()
    print(BANNER)
    print("📄 Document Ingestion Pipeline")
    print("=" * 50)

    # Load documents
    loader = DocumentLoader(settings.knowledge_base_path)
    documents = loader.load_directory()

    if not documents:
        print(f"\n⚠️  No PDF files found in: {settings.knowledge_base_path}")
        print("   Place your PDF files there and try again.")
        return

    # Chunk documents
    chunker = DocumentChunker()
    chunks = chunker.chunk_documents(documents)

    print(f"\n📊 Chunking Results:")
    print(f"   Pages loaded:  {len(documents)}")
    print(f"   Chunks created: {len(chunks)}")

    # Store in vector DB
    print(f"\n💾 Storing in ChromaDB ({settings.chroma_db_path})...")
    vector_store = ChromaVectorStore()

    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [c.metadata.get("chunk_id", str(i)) for i, c in enumerate(chunks)]

    vector_store.add_documents(texts=texts, metadatas=metadatas, ids=ids)

    stats = vector_store.get_collection_stats()
    print(f"\n✅ Ingestion complete!")
    print(f"   Collection: {stats['collection_name']}")
    print(f"   Total documents: {stats['document_count']}")


def cmd_query(args: argparse.Namespace) -> None:
    """Start interactive query mode."""
    from src.graph.workflow import build_workflow

    settings = get_settings()
    print(BANNER)
    print("💬 Interactive Query Mode")
    print("=" * 50)
    print("Type your questions below. Type 'quit' or 'exit' to stop.\n")

    # Build the graph
    graph = build_workflow(with_checkpointer=True)

    while True:
        try:
            query = input("\n🔹 You: ").strip()

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye!")
                break

            # Execute query through the graph
            thread_id = str(uuid.uuid4())[:8]
            config = {"configurable": {"thread_id": thread_id}}

            start = time.time()
            result = graph.invoke({"query": query}, config=config)
            elapsed = (time.time() - start) * 1000

            # Display result
            response = result.get("final_response", "No response generated.")
            confidence = result.get("confidence_score", 0.0)
            sources = result.get("sources", [])
            escalated = result.get("needs_escalation", False)

            print(f"\n🤖 Assistant: {response}")
            print(f"   ├─ Confidence: {confidence:.0%}")
            print(f"   ├─ Sources: {', '.join(sources) if sources else 'N/A'}")
            print(f"   ├─ Escalated: {'Yes ⚠️' if escalated else 'No'}")
            print(f"   └─ Time: {elapsed:.0f}ms")

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            logger.error(f"Query error: {e}", exc_info=True)


def cmd_serve(args: argparse.Namespace) -> None:
    """Start the FastAPI server."""
    import uvicorn

    settings = get_settings()
    port = args.port or settings.api_port
    host = args.host or settings.api_host

    print(BANNER)
    print("🚀 Starting FastAPI Server")
    print("=" * 50)
    print(f"   Host: {host}")
    print(f"   Port: {port}")
    print(f"   Docs: http://localhost:{port}/docs")
    print(f"   Health: http://localhost:{port}/health")
    print("=" * 50)

    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG Customer Support Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: python main.py query",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    sub_ingest = subparsers.add_parser("ingest", help="Ingest PDF documents")

    # Query command
    sub_query = subparsers.add_parser("query", help="Interactive query mode")

    # Serve command
    sub_serve = subparsers.add_parser("serve", help="Start FastAPI server")
    sub_serve.add_argument("--port", type=int, default=None, help="Server port")
    sub_serve.add_argument("--host", type=str, default=None, help="Server host")

    args = parser.parse_args()

    # Initialize logging
    settings = get_settings()
    setup_logging(log_level=settings.log_level)

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "serve":
        cmd_serve(args)
    else:
        print(BANNER)
        parser.print_help()


if __name__ == "__main__":
    main()
