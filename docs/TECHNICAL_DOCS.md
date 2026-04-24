# Technical Documentation — RAG Customer Support Assistant

**Version:** 1.0 | **Date:** April 2026

---

## 1. Introduction

### 1.1 What is RAG?

**Retrieval-Augmented Generation (RAG)** is an architecture that enhances LLM responses by first retrieving relevant context from an external knowledge base, then using that context to generate grounded answers. Unlike pure LLMs that rely solely on training data, RAG systems can access up-to-date, domain-specific information.

### 1.2 Why RAG vs Fine-Tuning?

| Aspect | RAG | Fine-Tuning |
|--------|-----|-------------|
| **Knowledge Updates** | Instant (just update documents) | Requires retraining |
| **Cost** | Lower (no GPU training needed) | High (compute-intensive) |
| **Hallucination** | Reduced (answers grounded in source) | Still possible |
| **Transparency** | Citable sources | Black box |
| **Setup Time** | Hours | Days to weeks |
| **Domain Adaptation** | Add PDFs to knowledge base | Curate training datasets |

For customer support, RAG is ideal because policies and procedures change frequently, and source attribution is critical for trust.

---

## 2. Architecture Walkthrough

The system follows a **three-layer architecture**:

1. **User Layer**: CLI, Streamlit UI, or FastAPI REST API
2. **Orchestration Layer**: LangGraph StateGraph with 7 nodes and conditional routing
3. **Data Layer**: PDF ingestion pipeline, ChromaDB vector store, sentence-transformers

**Query Flow:**
```
User Query → Input Validation → Semantic Retrieval → Quality Gate
  → LLM Generation → Confidence Gate → Response Delivery
```

At each gate, the system may route to Human-in-the-Loop (HITL) escalation instead of continuing automatically.

---

## 3. Design Decisions

### 3.1 Chunk Size: 1000 chars / 200 overlap

- **1000 characters** (~200 words): Large enough to preserve semantic context, small enough for precise retrieval
- **200-character overlap**: Prevents information loss at chunk boundaries
- **Splitter choice**: `RecursiveCharacterTextSplitter` splits by `["\n\n", "\n", ". ", " "]`, preserving natural paragraph and sentence boundaries

### 3.2 Embedding Model: all-MiniLM-L6-v2

- **384 dimensions**: Compact vectors reduce storage and search latency
- **Local inference**: No API costs, no network latency (~10ms per query)
- **Quality**: Top-tier performance on semantic similarity benchmarks for its size class
- **Normalized**: Outputs unit vectors, enabling direct cosine similarity

### 3.3 Retrieval Strategy

- **Primary**: Top-5 cosine similarity search
- **Filtering**: Discard results below 0.3 similarity threshold
- **Quality evaluation**: Check both top score and average score to determine context sufficiency

### 3.4 Prompt Engineering

The system prompt enforces strict grounding:
- "ONLY use information from the provided context"
- "NEVER make up or hallucinate information"
- Requires confidence self-assessment (HIGH/MEDIUM/LOW)
- The confidence marker is parsed into a 0-1 score for routing decisions

---

## 4. LangGraph Workflow

### 4.1 Node Responsibilities

| Node | What It Does | State Updates |
|------|-------------|---------------|
| **input_processor** | Validates query, detects complexity | `processed_query`, `query_complexity`, `needs_escalation` |
| **retrieval_node** | Searches ChromaDB, evaluates quality | `retrieved_chunks`, `retrieval_quality`, `formatted_context` |
| **quality_checker** | Checks if context is sufficient | `needs_escalation`, `escalation_reason` |
| **llm_generator** | Calls GPT-4o-mini with context | `llm_response`, `confidence_score` |
| **response_evaluator** | Checks confidence threshold | `needs_escalation`, `escalation_reason` |
| **hitl_node** | Gets human agent input | `human_response`, `final_response` |
| **output_formatter** | Compiles final response | `final_response`, `processing_time_ms` |

### 4.2 Graph Transitions

Three conditional routing points create a non-linear graph (not a simple pipeline):
1. **Post-input**: Routes to HITL if user explicitly asks for a human
2. **Post-quality**: Routes to HITL if retrieval quality is insufficient
3. **Post-evaluation**: Routes to HITL if LLM confidence is below threshold

---

## 5. Conditional Logic

### 5.1 Intent Detection

The system uses keyword-based heuristics for fast, deterministic intent detection:

- **Human request**: Keywords like "speak to", "human", "agent", "representative"
- **Sensitive topics**: Keywords like "lawsuit", "legal", "refund", "complaint"
- **Multi-topic**: Multiple question marks in query
- **Ambiguous**: Fewer than 3 words

### 5.2 Routing Logic

```python
def route_after_quality_check(state):
    if state["needs_escalation"]:
        return "hitl_node"      # Context insufficient
    return "llm_generator"      # Context is good, generate answer

def route_after_evaluation(state):
    if state["needs_escalation"]:
        return "hitl_node"      # Low confidence
    return "output_formatter"   # High confidence, deliver answer
```

---

## 6. Human-in-the-Loop

### 6.1 Benefits
- Handles edge cases that AI cannot confidently answer
- Prevents incorrect information from reaching customers
- Builds training data for future system improvements
- Handles sensitive/legal queries requiring human judgment

### 6.2 Limitations
- Adds latency (waiting for human response)
- Requires available human agents
- In-memory queue (lost on restart in current implementation)
- No priority-based routing yet

---

## 7. Trade-offs

| Decision | Trade-off |
|----------|-----------|
| **Local embeddings** | Faster + free vs. slightly lower quality than OpenAI embeddings |
| **GPT-4o-mini** | Cost-effective vs. less capable than GPT-4o |
| **Cosine similarity only** | Simpler vs. MMR for diversity |
| **In-memory HITL queue** | Simple vs. not persistent across restarts |
| **Keyword intent detection** | Fast + deterministic vs. less nuanced than LLM-based classification |
| **1000-char chunks** | Good context density vs. may split some complex explanations |

---

## 8. Testing Strategy

### 8.1 Sample Queries

| Query | Expected Behavior |
|-------|-------------------|
| "How do I reset my password?" | Direct answer from KB |
| "What are your refund policies?" | Direct answer from KB |
| "I want to speak to a human" | HITL escalation |
| "asdfghjkl" | Low similarity → HITL |
| "" (empty) | Validation error |
| "Tell me about quantum physics" | No context → HITL |

### 8.2 Edge Cases

- PDF with no extractable text (scanned images)
- Very long query (>2000 characters) → Pydantic validation
- Concurrent API requests → Thread-safe graph invocation
- ChromaDB collection empty → No results → HITL escalation
- OpenAI API key invalid → LLM error → Escalation

---

## 9. Future Enhancements

| Enhancement | Description | Priority |
|-------------|-------------|----------|
| **Multi-document support** | Ingest multiple formats (DOCX, TXT, HTML) | High |
| **Conversation memory** | Multi-turn context using LangGraph state persistence | High |
| **Feedback loop** | User ratings improve retrieval ranking | Medium |
| **Hybrid search** | Combine keyword (BM25) + semantic search | Medium |
| **Cloud deployment** | AWS/GCP with managed vector DB | Medium |
| **WebSocket HITL** | Real-time agent notification | Medium |
| **Response caching** | Cache frequent queries with Redis | Low |
| **Multi-language** | Support non-English documents and queries | Low |
| **Fine-tuned embeddings** | Domain-specific embedding model | Low |
