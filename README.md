# FX Execution Intelligence Copilot (SLM + RAG)

A lightweight Streamlit app that answers **execution-quality** questions for a brokerage by combining:
- **RAG over internal-style PDFs** (incident reports, SOPs/runbooks, release notes, periodic reports, policies)
- **RAG over event-window summaries generated from CSV execution logs**
- A **local LLM** via **Ollama** to produce answers that **cite sources** (e.g., `[S1]`, `[S2]`)

> ✅ **Note:** The sample PDFs and CSVs used for testing in this project are **AI-generated synthetic data** (no real company/vendor names, no real clients).

---

## What it does

- **Auto-indexes on startup** (no buttons to upload/index)
  - Reads PDFs from `data/pdfs/`
  - Reads CSVs from `data/csvs/` and converts them into **time-window event documents**
  - Stores embeddings + chunks locally (FAISS + pickle doc store)
  - Re-indexes only when files change

- **Minimal UI**
  - Question prompt
  - Top K sources
  - Candidate pool
  - Optional reranker toggle
  - Answer (with citations)

---

## Project structure

```text
project/
  app.py
  config.py
  requirements.txt

  data/
    pdfs/
    csvs/
    index/          # auto-created: vector.index + doc_store.pkl

  indexing/
    __init__.py
    chunking.py
    embedder.py
    event_generator.py
    indexer.py

  retrieval/
    __init__.py
    retriever.py

  model/
    __init__.py
    local_api.py
```

---

## Data format

### PDFs
Place PDFs in:
- `data/pdfs/`

Recommended types (mixed is fine):
- Incident reports / postmortems
- SOPs / runbooks
- Release notes
- Weekly / monthly KPI reports
- Policies / governance docs

### CSVs
Place CSVs in:
- `data/csvs/`

Recommended columns (used by event-window generation):
- `timestamp` (UTC ISO format preferred)
- `symbol`
- `spread`
- `slippage`
- `latency_ms`
- `rejected` (0/1 or True/False)
- `lp`
- `venue`

---

## Setup

### 1) Create and activate a Python 3.11 virtual environment (Windows PowerShell)

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation scripts, enable scripts for current user:

```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
### 2) Install and start Ollama

Install Ollama (Windows): https://ollama.com/download/windows

Verify it runs:
```
curl http://localhost:11434/api/tags
```
### 3) Pull a model
```
ollama pull llama3.1:8b
```
Run from the project root:
```
streamlit run app.py
```

Open:
```
http://localhost:8501
```

---
## Testing questions

Use these 4 prompts to validate end-to-end retrieval + citation behavior:

- Diagnose a slippage spike on NAS100: what evidence supports the likely cause, and what should I check next?

- Why did reject rate increase for GBPUSD? Identify the dominant reject code pattern from the sources and explain the likely cause (with citations).

- Find 3 similar historical events to an execution-quality degradation on XAUUSD around rollover, and summarize what mitigations were applied (with citations).

- According to the SOP/runbook, what are the first 5 triage steps for an execution-quality incident? Cite the source.
---
## Notes on “learning” vs “RAG”

This project is not training a new model. Instead, it:

- Builds an embedding index over documents and event summaries

- Retrieves the most relevant evidence

- Asks the local LLM to answer using only that evidence

This is ideal for:

- Operational incident triage

- Knowledge-base Q&A

- Similar-case retrieval

- “What to check next” guided by runbooks/policies