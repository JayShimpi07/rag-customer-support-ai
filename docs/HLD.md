# High-Level Design (HLD) — RAG Customer Support Assistant

**Version:** 1.0  
**Date:** April 2026  
**Author:** AI Systems Architecture Team

---

## 1. System Overview

### 1.1 Problem Definition

Customer support teams face increasing volumes of repetitive queries that consume significant human agent time. Traditional chatbots rely on rigid keyword matching and predefined flows, leading to poor user experience for nuanced questions.

This system implements a **Retrieval-Augmented Generation (RAG)** architecture that:
- Ingests organizational knowledge bases (PDFs)
- Understands natural language queries semantically
- Retrieves relevant context and generates grounded answers
- Intelligently routes complex or uncertain queries to human agents

### 1.2 Scope & Boundaries

**In Scope:**
- PDF document ingestion and processing
- Semantic search over knowledge base
- LLM-powered answer generation grounded in retrieved context
- Graph-based workflow orchestration with conditional routing
- Human-in-the-Loop (HITL) escalation for low-confidence scenarios
- REST API and web UI interfaces

**Out of Scope:**
- Real-time training / fine-tuning
- Multi-tenant isolation
- Payment processing or transaction handling
- Voice/phone channel integration

### 1.3 Assumptions

- Knowledge base documents are in English PDF format
- An OpenAI API key is available for LLM generation
- The system runs on a single node (horizontal scaling is a future enhancement)
- Human agents are available for HITL escalation during business hours

---

## 2. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER LAYER                                    │
│                                                                             │
│    ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐     │
│    │   CLI (main)  │    │ Streamlit UI │    │ REST API (FastAPI)       │     │
│    └──────┬───────┘    └──────┬───────┘    └──────────┬───────────────┘     │
└───────────┼────────────────────┼──────────────────────┼─────────────────────┘
            │                    │                      │
            └────────────────────┼──────────────────────┘
                                 │
┌────────────────────────────────┼────────────────────────────────────────────┐
│                        ORCHESTRATION LAYER                                  │
│                                │                                            │
│    ┌───────────────────────────▼──────────────────────────────────────┐     │
│    │                    LangGraph Workflow Engine                      │     │
│    │                                                                  │     │
│    │  ┌─────────┐   ┌──────────┐   ┌─────────┐   ┌───────────────┐  │     │
│    │  │  Input   │──▶│Retrieval │──▶│ Quality │──▶│ LLM Generator │  │     │
│    │  │Processor │   │  Node    │   │ Checker │   │               │  │     │
│    │  └─────────┘   └──────────┘   └────┬────┘   └───────┬───────┘  │     │
│    │                                    │                 │          │     │
│    │                              ┌─────▼─────┐   ┌──────▼────────┐ │     │
│    │                              │   HITL     │   │  Response     │ │     │
│    │                              │   Node     │   │  Evaluator    │ │     │
│    │                              └─────┬─────┘   └──────┬────────┘ │     │
│    │                                    │                 │          │     │
│    │                              ┌─────▼─────────────────▼────────┐│     │
│    │                              │      Output Formatter          ││     │
│    │                              └────────────────────────────────┘│     │
│    └──────────────────────────────────────────────────────────────────┘     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                 │
┌────────────────────────────────┼────────────────────────────────────────────┐
│                          DATA LAYER                                         │
│                                │                                            │
│    ┌───────────────┐    ┌──────▼────────┐    ┌─────────────────────────┐    │
│    │  PDF Ingestion │    │  ChromaDB     │    │  Embedding Model        │    │
│    │  Pipeline      │──▶│  Vector Store  │◀──│  (sentence-transformers) │    │
│    │                │    │  (Persistent)  │    │  all-MiniLM-L6-v2       │    │
│    └───────────────┘    └───────────────┘    └─────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Architecture Layers

| Layer | Purpose | Components |
|-------|---------|------------|
| **User Layer** | Entry points for user interaction | CLI, Streamlit UI, FastAPI REST API |
| **Orchestration Layer** | Workflow execution and decision-making | LangGraph StateGraph with 7 nodes and 3 conditional routing points |
| **Data Layer** | Storage, retrieval, and embedding | PDF ingestion pipeline, ChromaDB, sentence-transformers |

---

## 3. Component Descriptions

### 3.1 Document Loader
- **Technology:** LangChain `PyPDFLoader`
- **Purpose:** Load PDF files, extract text per page, enrich with metadata (filename, page number, document ID)
- **Input:** PDF file path or directory
- **Output:** List of LangChain `Document` objects

### 3.2 Chunking Strategy
- **Technology:** `RecursiveCharacterTextSplitter`
- **Strategy:** Hierarchical splitting by `["\n\n", "\n", ". ", " ", ""]`
- **Parameters:** chunk_size=1000, chunk_overlap=200
- **Rationale:** Preserves paragraph/sentence boundaries; 1000-char chunks balance context density with retrieval precision; 200-char overlap prevents information loss at boundaries

### 3.3 Embedding Model
- **Model:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Dimensions:** 384
- **Rationale:** Fast inference (CPU-friendly), no API cost, strong semantic quality for retrieval tasks, normalized embeddings for cosine similarity

### 3.4 Vector Store (ChromaDB)
- **Mode:** `PersistentClient` (disk-backed)
- **Distance Metric:** Cosine similarity
- **Rationale:** Zero-config, Python-native, persistent storage, no external database server needed, Rust-backed performance (v1.0+)

### 3.5 Retriever
- **Primary Strategy:** Cosine similarity search (top-k=5)
- **Quality Evaluation:** Checks average and top similarity scores against configurable thresholds
- **Context Formatting:** Structures retrieved chunks with source attribution for LLM consumption

### 3.6 LLM
- **Default Model:** OpenAI GPT-4o-mini
- **Prompt Design:** System prompt enforces grounded generation (answer only from context), includes confidence self-assessment (HIGH/MEDIUM/LOW)
- **Output Parsing:** Extracts answer text and maps confidence level to a 0-1 score

### 3.7 LangGraph Engine
- **Type:** `StateGraph` with `TypedDict` state
- **Nodes:** 7 functional nodes (input, retrieval, quality check, LLM, evaluation, HITL, output)
- **Routing:** 3 conditional edges (post-input, post-quality-check, post-evaluation)
- **Checkpointing:** In-memory checkpointer for HITL state persistence

### 3.8 Routing Layer
- **Post-Input:** Routes to HITL if user explicitly requests a human agent
- **Post-Quality-Check:** Routes to HITL if retrieval quality is insufficient (low similarity, no context)
- **Post-Evaluation:** Routes to HITL if LLM confidence is below threshold or response indicates uncertainty

### 3.9 HITL Module
- **Trigger Conditions:** Low similarity, no context, low confidence, explicit human request, sensitive topics
- **Mechanism:** Console prompt (CLI mode) or queue-based API (server mode)
- **Queue:** In-memory ordered dict with FIFO processing and max size limit

---

## 4. Data Flow

### 4.1 Ingestion Pipeline

```
PDF Files → Document Loader → Raw Pages → Chunker → Chunks
    → Embedding Model → Vectors → ChromaDB (persistent storage)
```

**Step-by-step:**
1. PDF files are placed in `data/knowledge_base/`
2. `DocumentLoader` uses PyPDF to extract text per page with metadata
3. `DocumentChunker` splits pages into ~1000-char chunks with 200-char overlap
4. `EmbeddingService` generates 384-dim vectors for each chunk
5. `ChromaVectorStore` stores (text, vector, metadata) tuples persistently

### 4.2 Query Lifecycle

```
User Query → Input Processor → Retrieval → Quality Check
  → [if sufficient] → LLM Generator → Response Evaluator
    → [if confident] → Output Formatter → Response
    → [if not confident] → HITL Node → Output Formatter → Response
  → [if insufficient] → HITL Node → Output Formatter → Response
```

**Step-by-step:**
1. User submits a query (CLI/UI/API)
2. **Input Processor:** Validates, cleans, and analyzes query complexity
3. **Retrieval Node:** Embeds query, searches ChromaDB, returns top-k chunks with scores
4. **Quality Checker:** Evaluates if retrieved context is sufficient (score thresholds)
5. **LLM Generator:** Sends query + context to GPT-4o-mini with grounding prompt
6. **Response Evaluator:** Checks LLM confidence and response quality
7. **Output Formatter:** Compiles final response with sources and timing
8. Response delivered to user

---

## 5. Technology Justification

| Technology | Alternative Considered | Why Chosen |
|---|---|---|
| **ChromaDB** | Pinecone, Weaviate, FAISS | Zero-config, persistent, Python-native, no external server, Rust performance |
| **LangGraph** | LangChain LCEL, custom DAG | First-class state management, conditional routing, cycles, HITL support via checkpointing |
| **GPT-4o-mini** | Llama 3, Mistral, Claude | Best quality/cost ratio, reliable API, easy swapping via config |
| **sentence-transformers** | OpenAI embeddings, Cohere | Free (local), fast, no API latency, strong quality for retrieval |
| **FastAPI** | Flask, Django | Async-native, auto-OpenAPI docs, Pydantic integration, production-ready |
| **RecursiveCharacterTextSplitter** | Fixed-size, semantic chunking | Preserves natural text boundaries without requiring additional ML models |

---

## 6. Scalability

### 6.1 Handling Large PDFs
- Batch processing: Chunks are embedded in batches of 32
- ChromaDB upserts in batches of 100 to manage memory
- Streaming ingestion via file upload API

### 6.2 Concurrent Users
- FastAPI's async architecture handles concurrent requests efficiently
- Each query gets an isolated graph invocation with unique thread ID
- ChromaDB supports concurrent reads

### 6.3 Latency Optimization
- Local embeddings (~10ms per query) vs API-based (~200ms)
- ChromaDB HNSW index for approximate nearest neighbor search
- Lazy resource loading (graph, models initialized on first request)

### 6.4 Caching Strategies
- **Embedding cache:** Sentence-transformers caches model in memory after first load
- **Collection reuse:** ChromaDB `get_or_create_collection` avoids redundant initialization
- **Future:** Add Redis-based response caching for repeated queries
