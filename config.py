# Configuration for the FX Execution Intelligence Copilot (SLM + RAG)

import os

# Embeddings
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Optional reranker (CrossEncoder). If missing, the app will gracefully fall back.
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ENABLE_RERANKER_BY_DEFAULT = False

# Chunking (characters)
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Data folders (auto indexed)
DATA_DIR = "data"
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
CSV_DIR = os.path.join(DATA_DIR, "csvs")

# Storage for FAISS + doc store
INDEX_DIR = os.path.join(DATA_DIR, "index")
INDEX_PATH = os.path.join(INDEX_DIR, "vector.index")
DOC_STORE_PATH = os.path.join(INDEX_DIR, "doc_store.pkl")

# Event-document generation defaults (from execution logs)
DEFAULT_TIME_COL = "timestamp"
DEFAULT_SYMBOL_COL = "symbol"

DEFAULT_SPREAD_COL = "spread"
DEFAULT_SLIPPAGE_COL = "slippage"
DEFAULT_LATENCY_COL = "latency_ms"
DEFAULT_REJECT_COL = "rejected"
DEFAULT_LP_COL = "lp"
DEFAULT_VENUE_COL = "venue"

DEFAULT_EVENT_WINDOW = "5min"

# Local model (Ollama)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TEMPERATURE = 0.2
OLLAMA_MAX_TOKENS = 700
