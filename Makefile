# ============================================================
# RAG Customer Support Assistant — Makefile
# ============================================================

.PHONY: help setup install install-dev env ingest serve ui test lint clean docker-build docker-up docker-down

PYTHON := python
PIP := pip
VENV := venv

help: ## Show this help message
	@echo ============================================================
	@echo  RAG Customer Support Assistant - Available Commands
	@echo ============================================================
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ── Setup ─────────────────────────────────────────────────

setup: env install init-dirs ## Full project setup (venv + deps + dirs)
	@echo.
	@echo [OK] Setup complete! Activate your venv:
	@echo   Windows:  venv\Scripts\activate
	@echo   Linux:    source venv/bin/activate
	@echo.
	@echo Then copy .env.example to .env and add your API key.

env: ## Create virtual environment
	$(PYTHON) -m venv $(VENV)
	@echo [OK] Virtual environment created at ./$(VENV)

install: ## Install production dependencies
	$(PIP) install -r requirements.txt

install-dev: ## Install development dependencies
	$(PIP) install -r requirements-dev.txt

init-dirs: ## Create required directories
	@if not exist "data\knowledge_base" mkdir "data\knowledge_base"
	@if not exist "chroma_db" mkdir "chroma_db"
	@if not exist "logs" mkdir "logs"
	@echo [OK] Directories initialized

copy-env: ## Copy .env.example to .env
	@if not exist ".env" copy .env.example .env
	@echo [OK] .env file created — edit it with your API keys

# ── Run ───────────────────────────────────────────────────

ingest: ## Ingest PDF documents into vector store
	$(PYTHON) main.py ingest

query: ## Start interactive query mode
	$(PYTHON) main.py query

serve: ## Start FastAPI server
	$(PYTHON) main.py serve

ui: ## Start Streamlit UI
	streamlit run streamlit_app.py

# ── Quality ───────────────────────────────────────────────

test: ## Run all tests
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=html --cov-report=term

lint: ## Run linter
	ruff check src/ tests/

format: ## Auto-format code
	black src/ tests/
	isort src/ tests/

# ── Docker ────────────────────────────────────────────────

docker-build: ## Build Docker image
	docker build -t rag-support-assistant .

docker-up: ## Start services with Docker Compose
	docker-compose up -d

docker-down: ## Stop Docker Compose services
	docker-compose down

# ── Cleanup ───────────────────────────────────────────────

clean: ## Remove build artifacts and caches
	@if exist "__pycache__" rmdir /s /q __pycache__
	@if exist ".pytest_cache" rmdir /s /q .pytest_cache
	@if exist "htmlcov" rmdir /s /q htmlcov
	@if exist ".coverage" del .coverage
	@echo [OK] Cleaned up build artifacts

clean-db: ## Remove ChromaDB data (WARNING: deletes all vectors)
	@if exist "chroma_db" rmdir /s /q chroma_db
	@echo [OK] ChromaDB data removed
