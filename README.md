# Vectorless RAG

A complete end-to-end RAG system with **no vector embeddings** and **no vector database**.

Retrieval uses a **BM25 + TF-IDF hybrid** merged with **Reciprocal Rank Fusion (RRF)**.  
Generation uses **DeepSeek-R1** (or any other model) via **Ollama**.

## How it works

```
Documents (PDF/TXT/MD/URL)
    ↓
Chunker (word-level, configurable size + overlap)
    ↓
Inverted Index (BM25 term-frequency + TF-IDF corpus-rarity scores stored as JSON)
    ↓
Query → BM25 ranked list + TF-IDF ranked list → RRF merge → Top-K chunks
    ↓
Ollama (DeepSeek-R1) generates an answer grounded in retrieved context
```

**Why no vectors?**
- No GPU or embedding API needed — runs entirely on CPU
- Fully interpretable: you can inspect exactly why a chunk was retrieved
- BM25 is competitive with dense retrieval for keyword-heavy domains
- Zero cost for indexing (no embedding API calls)
- Privacy-first: everything stays local on your machine

## Setup

### 1. Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running

### 2. Install

```bash
git clone https://github.com/manoprasad2006/nlp-vectorlessrag.git
cd nlp-vectorlessrag
pip install -r backend/requirements.txt
```

### 3. Run

On Windows:
```powershell
.\start.ps1
```

On Linux/Mac:
```bash
bash start.sh
```

The script will automatically check for Ollama, pull the `deepseek-r1:1.5b` model if missing, and open the browser at `http://127.0.0.1:8000`.

## Features

- **Index Tree Visualizer**: A built-in interactive tool to visualize your inverted index tree and BM25 scores in real-time.
- **Hybrid Search**: Combines keyword importance (BM25) with corpus rarity (TF-IDF).
- **RRF Re-ranking**: Ensures the best results from both algorithms are surfaced.
- **Local LLM**: Powered by Ollama for 100% private data processing.

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Server status + index size |
| GET | /stats | Document and chunk counts |
| GET | /visualizer | Open the Index Tree Visualizer |
| POST | /ingest/file | Upload a PDF, TXT, or MD file |
| POST | /ingest/url | Fetch and index a web URL |
| POST | /query | Ask a question, get an answer + sources |
| DELETE | /index | Clear the entire index |

## Project structure

```
nlp-vectorlessrag/
├── backend/
│   ├── rag_engine.py   # BM25 + TF-IDF + RRF retrieval engine
│   └── main.py         # FastAPI server
├── frontend/
│   └── index.html      # Single-file chat UI
├── data/
│   ├── docs/           # Uploaded document storage
│   └── index.json      # Persisted inverted index
├── tree_visualizer.html # Inverted index visualizer
├── start.ps1           # Windows startup script
├── start.sh            # Linux startup script
└── README.md
```

## Retrieval algorithm details

**BM25** — term frequency saturation prevents high-frequency terms from dominating:
```
BM25(t, d) = IDF(t) × (tf × (k1+1)) / (tf + k1 × (1 - b + b×|d|/avgdl))
```
Parameters: k1=1.5, b=0.75

**TF-IDF** — rewards terms rare in the corpus:
```
TFIDF(t, d) = (count(t,d) / |d|) × log((N+1)/(df+1)) + 1
```

**RRF** — merges ranked lists without needing comparable score scales:
```
RRF(d) = Σ 1 / (k + rank_i(d))
```
k=60
