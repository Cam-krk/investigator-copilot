# Investigator Copilot — Post-Payment Fraud Detection & Transaction Graph

> **Explainable AI (XAI) post-payment procurement fraud investigation platform.**  
> Combines IDF-calibrated multi-signal risk scoring, an interactive transaction–vendor network graph, semantic retrieval via Qdrant, and a conversational Investigator Copilot.

---

## Core Capabilities

- **Calibrated Risk Scorecard (`0–100`)** — Aggregates 10 statistical, vector, graph, and LLM anomaly signals per invoice with weights calibrated via Inverse Document Frequency (IDF) analysis across 2,000 transactions.
- **Interactive Transaction–Vendor Graph (`/api/graph`)** — Visualizes supplier–invoice clusters with risk-colored, amount-scaled nodes to identify duplicate billing, high-variance vendors, and suspicious hubs.
- **Investigator Copilot (`/api/explain/{id}`, `/api/chat`)** — Explains in plain language *why* an invoice was flagged (e.g. `High Amount`, `Near Duplicate`, `Vague Description`, `Vendor Twin`) and supports analyst follow-up questions with human-in-the-loop decisions (`Approve & Clear` / `Escalate`).
- **Vendor Fraud Risk Profiling (`/api/vendors`, `/api/vendors/{vendor_id}`)** — Aggregates transaction anomalies, peak severity, and flagged spend into `HIGH` / `MEDIUM` / `LOW` supplier profiles with drill-down invoice inspection.
- **Hybrid Vector Search & Similar Cases (`/api/search`, `/api/investigate/{id}`)** — Semantic search with Reciprocal Rank Fusion (RRF) and Qdrant Recommend (`BEST_SCORE`) nearest-neighbor lookup.
- **Flexible Storage Modes** — Connects automatically to a remote/Docker Qdrant server (`QDRANT_URL`), a persistent local on-disk Qdrant store (`backend/data/qdrant_local`, seeded via `seed_local_qdrant.py`), or a zero-setup offline fallback dataset.

---

## Architecture & Directory Structure

```text
investigator-copilot/
|-- README.md
|-- requirements.txt
|-- pyproject.toml
|-- .env.example
|-- .gitignore
|
|-- backend/
|   |-- __init__.py
|   |-- main.py                        # FastAPI server, lifespan, REST API & frontend serving
|   |-- services/
|   |   |-- __init__.py
|   |   |-- risk_scorecard.py          # 10-signal IDF-calibrated risk scoring engine (0–100)
|   |   |-- vendor_analysis.py         # Vendor-level fraud aggregation & risk profiling
|   |   |-- llm_service.py             # Unified local GGUF / remote OpenAI-compatible LLM client
|   |   `-- embeddings_service.py      # Unified local GGUF / remote embeddings client
|   |-- data/
|   |   `-- llm_scores_cache.json      # Cached LLM coherence scores for offline demo startup
|   `-- scripts/
|       |-- calibrate_weights.py       # IDF frequency & Jaccard correlation calibration script
|       `-- seed_local_qdrant.py       # Seeds a local persistent Qdrant DB with Ollama embeddings
|
`-- frontend/
    `-- index.html                     # React 18 + Tailwind Dashboard, Vendor Profiles, Graph & Search UI
```

---

## Calibrated Risk Signals (`backend/services/risk_scorecard.py`)

| Signal | Weight | Detection Logic |
| :--- | :---: | :--- |
| **High Amount** | `+30` | Transaction amount Z-score `> 2` |
| **Vector Outlier** | `+30` | High semantic distance from embedding centroid |
| **Near Duplicate** | `+25` | Cosine similarity `> 0.998` with another invoice |
| **Vague Description** | `+20` | Generic/vague keyword ratio `>= 50%` |
| **LLM Incoherence** | `+20` | Low semantic coherence judgment (`<= 3/10`) |
| **New Vendor** | `+15` | Vendor with `<= 5` historical transactions |
| **Vendor Variance** | `+15` | High invoice amount coefficient of variation (`CV > 1.5`) |
| **Vendor Twin (Graph)** | `+15` | Semantic twin profile (`sim > 0.95`, potential shell entity) |
| **Cross-Category (Graph)** | `+15` | Product–vendor category mismatch |
| **LLM Suspicion** | `+10` | Partial LLM doubt (`4–5/10`) |

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Qdrant & LLM (optional)
Copy `.env.example` to `.env` to configure your Qdrant instance and an Ollama / OpenAI-compatible LLM & embeddings endpoint:
```bash
cp .env.example .env
```

To run with a **persistent local Qdrant database** (no Docker required) embedded with Ollama `nomic-embed-text`:
```bash
python backend/scripts/seed_local_qdrant.py
```
*If neither a remote Qdrant server nor a local Qdrant store is present, the backend automatically loads a deterministic 2,000-transaction offline demo dataset.*

### 3. Run the application
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 6972 --reload
```
Then open **`http://127.0.0.1:6972`** in your browser. Interactive API docs are available at **`/docs`** and live connection status at **`/api/status`**.
