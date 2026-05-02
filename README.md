# Vectorless RAG

A complete end-to-end RAG system with **no vector embeddings** and **no vector database**.

Retrieval uses a **BM25 + TF-IDF hybrid** merged with **Reciprocal Rank Fusion (RRF)**.  
Generation uses **Claude** via the Anthropic API.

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
Claude generates an answer grounded in retrieved context
```

**Why no vectors?**
- No GPU or embedding API needed — runs entirely on CPU
- Fully interpretable: you can inspect exactly why a chunk was retrieved
- BM25 is competitive with dense retrieval for keyword-heavy domains
- Zero cost for indexing (no embedding API calls)

## Setup

### 1. Prerequisites

- Python 3.11+
- An Anthropic API key

### 2. Install

```bash
git clone <your-repo>
cd vectorless-rag
pip install -r requirements.txt
```

### 3. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Run

```bash
bash start.sh
# or directly:
cd backend && uvicorn main:app --reload
```

Open http://localhost:8000 in your browser.

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Server status + index size |
| GET | /stats | Document and chunk counts |
| POST | /ingest/file | Upload a PDF, TXT, or MD file |
| POST | /ingest/url | Fetch and index a web URL |
| POST | /query | Ask a question, get an answer + sources |
| DELETE | /index | Clear the entire index |

### Query request body

```json
{
  "question": "What is the refund policy?",
  "top_k": 5
}
```

### Query response

```json
{
  "answer": "According to [Source 1], the refund policy...",
  "sources": [
    {
      "source": "policy.pdf",
      "chunk_index": 3,
      "score": 0.028571,
      "bm25_rank": 1,
      "tfidf_rank": 2,
      "preview": "The refund window is 30 days..."
    }
  ],
  "chunks_used": 5
}
```

## Configuration (environment variables)

| Variable | Default | Description |
|----------|---------|-------------|
| ANTHROPIC_API_KEY | — | **Required** |
| INDEX_PATH | data/index.json | Where the index is persisted |
| UPLOAD_DIR | data/docs | Where uploaded files are stored |
| TOP_K | 5 | Default number of chunks to retrieve |
| CHUNK_SIZE | 400 | Words per chunk |
| OVERLAP | 80 | Overlap between adjacent chunks |
| CLAUDE_MODEL | claude-sonnet-4-20250514 | Model used for generation |

## Deploying

### Railway / Render / Fly.io

1. Push the repo
2. Set `ANTHROPIC_API_KEY` as a secret environment variable
3. Set start command: `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
ENV ANTHROPIC_API_KEY=""
CMD ["sh", "-c", "cd backend && uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

```bash
docker build -t vectorless-rag .
docker run -e ANTHROPIC_API_KEY=sk-... -p 8000:8000 vectorless-rag
```

## Project structure

```
vectorless-rag/
├── backend/
│   ├── rag_engine.py   # BM25 + TF-IDF + RRF retrieval engine
│   └── main.py         # FastAPI server
├── frontend/
│   └── index.html      # Single-file chat UI (served by FastAPI)
├── data/
│   ├── docs/           # Uploaded document storage
│   └── index.json      # Persisted inverted index
├── requirements.txt
├── start.sh
└── README.md
```

## Retrieval algorithm details

**BM25** — term frequency saturation prevents high-frequency terms from dominating:
```
BM25(t, d) = IDF(t) × (tf × (k1+1)) / (tf + k1 × (1 - b + b×|d|/avgdl))
```
Parameters: k1=1.5 (saturation), b=0.75 (length normalisation)

**TF-IDF** — rewards terms rare in the corpus:
```
TFIDF(t, d) = (count(t,d) / |d|) × log((N+1)/(df+1)) + 1
```

**RRF** — merges ranked lists without needing comparable score scales:
```
RRF(d) = Σ 1 / (k + rank_i(d))
```
k=60 (dampens top-rank advantage)
