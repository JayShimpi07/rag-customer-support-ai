<div align="center">

# 🤖 RAG Customer Support Assistant

### Intelligent AI-Powered Support with LangGraph Orchestration & Human-in-the-Loop

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F00?style=for-the-badge)](https://trychroma.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)

<br/>

**A production-grade Retrieval-Augmented Generation system that intelligently answers customer queries from your knowledge base, with graph-based workflow orchestration and automatic escalation to human agents when AI confidence is low.**

[Getting Started](#-getting-started) · [Architecture](#-architecture) · [Features](#-features) · [API Docs](#-api-endpoints) · [Documentation](#-documentation)

</div>

---

## 📋 Problem Statement

Customer support teams are overwhelmed by repetitive queries that consume human agent time. Traditional chatbots use rigid keyword matching, leading to poor user experience. **This system solves that** by:

- 📄 **Ingesting** organizational knowledge bases (PDFs)
- 🔍 **Understanding** natural language queries semantically
- 🎯 **Retrieving** relevant context using vector similarity search
- 💡 **Generating** grounded, accurate answers using LLMs
- 🔀 **Routing** complex queries intelligently through a decision graph
- 👤 **Escalating** to human agents when AI confidence is insufficient

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                          USER LAYER                              │
│   ┌──────────┐    ┌──────────────┐    ┌───────────────────┐     │
│   │   CLI    │    │ Streamlit UI │    │ FastAPI REST API   │     │
│   └────┬─────┘    └──────┬───────┘    └─────────┬─────────┘     │
└────────┼─────────────────┼──────────────────────┼────────────────┘
         └─────────────────┼──────────────────────┘
                           │
┌──────────────────────────┼───────────────────────────────────────┐
│                  ORCHESTRATION LAYER (LangGraph)                  │
│                          │                                       │
│   Input ──▶ Retrieval ──▶ Quality Gate ──▶ LLM ──▶ Eval Gate    │
│     │                        │                        │          │
│     ▼                        ▼                        ▼          │
│   [HITL] ◄──────────── [HITL] ◄──────────────── [HITL]          │
│     │                        │                        │          │
│     └────────────────────────┼────────────────────────┘          │
│                              ▼                                   │
│                        Output Formatter ──▶ Response              │
└──────────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────┼───────────────────────────────────────┐
│                       DATA LAYER                                  │
│   ┌─────────────┐  ┌────┴──────────┐  ┌───────────────────────┐ │
│   │ PDF Loader  │  │   ChromaDB    │  │ Sentence-Transformers │ │
│   │ + Chunker   │─▶│ Vector Store  │◀─│  (all-MiniLM-L6-v2)  │ │
│   └─────────────┘  └───────────────┘  └───────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Orchestration** | LangGraph StateGraph | Graph-based routing, conditional edges, HITL support via checkpointing |
| **Vector DB** | ChromaDB (persistent) | Zero-config, Python-native, disk-backed, Rust performance |
| **Embeddings** | all-MiniLM-L6-v2 | Local inference (free, fast), 384-dim, strong quality |
| **LLM** | GPT-4o-mini | Best cost/quality ratio, easily swappable |
| **Chunking** | RecursiveCharacterTextSplitter | Preserves paragraph/sentence boundaries |

---

## ✨ Features

### 🔄 Graph-Based Workflow (Not a Linear Pipeline)
The LangGraph engine routes queries through 7 specialized nodes with **3 conditional decision points**:

```
Input → Retrieval → Quality Gate → LLM → Confidence Gate → Output
            ↓              ↓               ↓
         [HITL]         [HITL]          [HITL]
```

### 🎯 Intelligent Routing
- **Low similarity scores** → Escalate to human
- **No relevant context** → Escalate to human
- **Complex multi-topic queries** → Escalate to human
- **Explicit human requests** → Immediate escalation
- **Sensitive topics** (legal, complaints) → Immediate escalation

### 👤 Human-in-the-Loop (HITL)
- CLI mode: Interactive console prompts for human agents
- API mode: Queue-based escalation with REST endpoints
- Human responses are reintegrated into the graph state

### 📊 Production Features
- **Centralized logging** with colored console output + file rotation
- **Type-safe configuration** via Pydantic Settings with validation
- **Docker support** with multi-stage builds and persistent volumes
- **Comprehensive tests** with mocked LLM calls
- **REST API** with auto-generated OpenAPI docs
- **Streamlit UI** for interactive querying and document upload

---

## 📁 Project Structure

```
FinalProject/
├── 📄 main.py                    # CLI entry point (ingest/query/serve)
├── 🎨 streamlit_app.py           # Web UI
├── 🐳 Dockerfile                 # Multi-stage production build
├── 🐳 docker-compose.yml         # API + UI services
├── ⚙️ Makefile                   # Dev commands (setup/test/lint/docker)
├── 📋 requirements.txt           # Production dependencies
├── 📋 requirements-dev.txt       # Dev/test dependencies
├── 🔒 .env.example               # Environment variable template
├── 🚫 .gitignore                 # Comprehensive ignore rules
│
├── src/                          # Core application code
│   ├── config.py                 # Type-safe config (Pydantic Settings)
│   ├── models.py                 # Pydantic schemas for all data
│   ├── logger.py                 # Centralized logging system
│   ├── ingestion/                # Document processing
│   │   ├── loader.py             #   PDF loading + metadata extraction
│   │   └── chunker.py            #   Recursive text splitting
│   ├── embeddings/
│   │   └── embedding_service.py  #   Sentence-transformer embeddings
│   ├── vectorstore/
│   │   └── chroma_store.py       #   ChromaDB operations
│   ├── retrieval/
│   │   └── retriever.py          #   Semantic search + quality eval
│   ├── llm/
│   │   └── llm_service.py        #   LLM generation + confidence parsing
│   ├── graph/                    # LangGraph workflow engine
│   │   ├── state.py              #   GraphState TypedDict
│   │   ├── nodes.py              #   7 node functions
│   │   ├── routing.py            #   3 conditional routers
│   │   └── workflow.py           #   Graph assembly + compilation
│   ├── hitl/
│   │   └── hitl_handler.py       #   Escalation queue management
│   └── api/
│       └── server.py             #   FastAPI endpoints
│
├── docs/                         # Design documentation
│   ├── HLD.md                    # High-Level Design
│   ├── LLD.md                    # Low-Level Design
│   └── TECHNICAL_DOCS.md         # Technical documentation
│
├── tests/                        # Test suite
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_graph.py
│   └── test_api.py
│
├── data/knowledge_base/          # Place PDF files here
└── chroma_db/                    # Persistent vector storage (auto-created)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))

### Quick Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/rag-customer-support.git
cd rag-customer-support

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Add knowledge base PDFs
# Place your PDF files in data/knowledge_base/

# 6. Ingest documents
python main.py ingest

# 7. Start querying!
python main.py query
```

### Using Make (Alternative)

```bash
make setup        # Create venv + install deps + init dirs
make copy-env     # Create .env from template
make ingest       # Ingest PDFs
make query        # Interactive query mode
make serve        # Start API server
make ui           # Start Streamlit UI
make test         # Run tests
```

### Using Docker

```bash
# Build and start all services
docker-compose up -d

# API available at: http://localhost:8000/docs
# UI available at:  http://localhost:8501
```

---

## 💻 Usage

### CLI Mode

```bash
# Ingest documents
python main.py ingest

# Interactive query mode
python main.py query

# Start API server
python main.py serve --port 8000
```

### Example Queries

```
🔹 You: How do I reset my password?
🤖 Assistant: To reset your password, navigate to Settings > Security...
   ├─ Confidence: 90%
   ├─ Sources: user_guide.pdf
   ├─ Escalated: No
   └─ Time: 1234ms

🔹 You: I want to speak to a human agent
🚨 HUMAN ESCALATION REQUIRED
   Query: I want to speak to a human agent
   Reason: user_requested_human

🔹 You: What is quantum physics?
🤖 Assistant: Your query has been escalated to a human agent...
   ├─ Confidence: 0%
   ├─ Escalated: Yes ⚠️
   └─ Reason: no_relevant_context
```

### Streamlit UI

```bash
streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

---

## 🔌 API Endpoints

Start the API server with `python main.py serve`, then visit `http://localhost:8000/docs` for interactive documentation.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Submit a question |
| `POST` | `/ingest` | Upload a PDF document |
| `GET` | `/health` | System health check |
| `GET` | `/stats` | System statistics |
| `GET` | `/hitl/pending` | Pending human escalations |
| `POST` | `/hitl/respond` | Submit human response |

### Example API Call

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I reset my password?"}'
```

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [HLD.md](docs/HLD.md) | System architecture, component descriptions, data flow |
| [LLD.md](docs/LLD.md) | Module specs, data structures, routing logic |
| [TECHNICAL_DOCS.md](docs/TECHNICAL_DOCS.md) | RAG concepts, design decisions, trade-offs |

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=src --cov-report=html

# Run specific test file
python -m pytest tests/test_graph.py -v
```

---

## 🔮 Future Enhancements

- [ ] Multi-format document support (DOCX, TXT, HTML)
- [ ] Conversation memory (multi-turn)
- [ ] User feedback loop for retrieval improvement
- [ ] Hybrid search (BM25 + semantic)
- [ ] WebSocket-based real-time HITL notifications
- [ ] Cloud deployment (AWS/GCP)
- [ ] Response caching with Redis
- [ ] Multi-language support

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.11+ |
| **Orchestration** | LangGraph (StateGraph) |
| **LLM Framework** | LangChain |
| **Vector Database** | ChromaDB (persistent) |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) |
| **LLM** | OpenAI GPT-4o-mini |
| **API** | FastAPI + Uvicorn |
| **UI** | Streamlit |
| **Containerization** | Docker + Docker Compose |
| **Config** | Pydantic Settings + python-dotenv |
| **Testing** | Pytest |

---

<div align="center">

**Built with ❤️ using LangGraph + ChromaDB + FastAPI**

</div>
