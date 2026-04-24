# Low-Level Design (LLD) — RAG Customer Support Assistant

**Version:** 1.0 | **Date:** April 2026

---

## 1. Module Definitions

### 1.1 Document Processing (`src/ingestion/`)

| Class | Key Methods |
|-------|-------------|
| `DocumentLoader` | `load_pdf(path) → list[Document]`, `load_directory() → list[Document]` |
| `DocumentChunker` | `chunk_documents(docs) → list[Document]`, `chunk_text(text) → list[Document]` |

### 1.2 Embedding Module (`src/embeddings/`)

| Class | Key Methods |
|-------|-------------|
| `EmbeddingService` | `embed_documents(texts) → list[list[float]]`, `embed_query(text) → list[float]` |

### 1.3 Vector Storage (`src/vectorstore/`)

| Class | Key Methods |
|-------|-------------|
| `ChromaVectorStore` | `add_documents(texts, metadatas, ids) → int`, `similarity_search(query, top_k) → list[dict]` |

### 1.4 Retrieval (`src/retrieval/`)

| Class | Key Methods |
|-------|-------------|
| `ContextRetriever` | `retrieve(query) → list[dict]`, `evaluate_retrieval_quality(results) → dict`, `format_context(results) → str` |

### 1.5 LLM (`src/llm/`)

| Class | Key Methods |
|-------|-------------|
| `LLMService` | `generate_response(query, context) → dict`, `detect_query_complexity(query) → dict` |

### 1.6 HITL (`src/hitl/`)

| Class | Key Methods |
|-------|-------------|
| `HITLHandler` | `create_escalation(...) → str`, `submit_response(id, text) → bool`, `get_pending_escalations() → list` |

---

## 2. Data Structures

### 2.1 GraphState (TypedDict)

```python
class GraphState(TypedDict, total=False):
    query: str                          # Original user question
    processed_query: str                # Cleaned query
    query_complexity: dict[str, Any]    # {is_complex, is_multi_topic, needs_human, reason}
    retrieved_chunks: list[dict]        # [{content, score, metadata}, ...]
    retrieval_quality: dict[str, Any]   # {is_sufficient, avg_score, top_score, reason}
    formatted_context: str              # Context string for LLM
    llm_response: str                   # Generated answer
    confidence_score: float             # 0.0 - 1.0
    needs_escalation: bool              # Whether to escalate
    escalation_reason: str              # Reason code
    human_response: str                 # Human agent's response
    final_response: str                 # Final answer
    sources: list[str]                  # Source filenames
    error: str                          # Error message
    processing_time_ms: float           # Processing time
    metadata: dict[str, Any]            # Tracking data
```

### 2.2 API Schemas

**POST /query** — Request:
```json
{"query": "How do I reset my password?", "thread_id": "abc123"}
```

**POST /query** — Response:
```json
{
    "query": "How do I reset my password?",
    "response": "To reset your password...",
    "status": "answered",
    "confidence": 0.9,
    "sources": ["user_guide.pdf"],
    "retrieved_chunks": 5,
    "escalated": false,
    "processing_time_ms": 1234.56
}
```

---

## 3. LangGraph Workflow

### 3.1 Nodes

| Node | Type | Purpose |
|------|------|---------|
| `input_processor` | Processing | Validate, clean, detect complexity |
| `retrieval_node` | Processing | Embed query, search ChromaDB |
| `quality_checker` | Decision | Evaluate context sufficiency |
| `llm_generator` | Processing | Generate grounded response |
| `response_evaluator` | Decision | Check confidence level |
| `hitl_node` | I/O | Human agent interaction |
| `output_formatter` | Output | Compile final response |

### 3.2 Edges & Routing

| Source → Target | Type | Condition |
|----------------|------|-----------|
| `input_processor → retrieval_node` | Conditional | Normal flow |
| `input_processor → hitl_node` | Conditional | User requested human |
| `input_processor → output_formatter` | Conditional | Input error |
| `retrieval_node → quality_checker` | Fixed | Always |
| `quality_checker → llm_generator` | Conditional | Context sufficient |
| `quality_checker → hitl_node` | Conditional | Context insufficient |
| `llm_generator → response_evaluator` | Fixed | Always |
| `response_evaluator → output_formatter` | Conditional | High confidence |
| `response_evaluator → hitl_node` | Conditional | Low confidence |
| `hitl_node → output_formatter` | Fixed | Always |
| `output_formatter → END` | Fixed | Always |

### 3.3 Escalation Triggers

| Trigger | Threshold | Module |
|---------|-----------|--------|
| Low similarity | `top_score < 0.3` | `quality_checker` |
| No chunks | `len(results) == 0` | `quality_checker` |
| Low confidence | `confidence < 0.4` | `response_evaluator` |
| LLM uncertain | Text pattern match | `response_evaluator` |
| Human request | Keyword match | `input_processor` |
| Sensitive topic | Keyword match | `input_processor` |

---

## 4. API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/stats` | System statistics |
| `POST` | `/query` | Submit query |
| `POST` | `/ingest` | Upload PDF |
| `GET` | `/hitl/pending` | Pending escalations |
| `POST` | `/hitl/respond` | Submit human response |

---

## 5. Error Handling

| Scenario | Detection | Recovery |
|----------|-----------|----------|
| No relevant chunks | Empty filtered results | Escalate to HITL |
| Embedding failure | Exception caught | Log + return error state |
| LLM timeout | 30s timeout | Return timeout error |
| Empty query | Length check | Return validation error |
| Corrupt PDF | PyPDF exception | Skip file, log warning |
| Missing API key | Settings validation | Error on first LLM call |
