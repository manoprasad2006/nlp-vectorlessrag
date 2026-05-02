"""
Vectorless RAG — FastAPI backend
Endpoints: upload docs, query, list docs, delete index
"""

import os
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

import ollama
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dataclasses import asdict
from pydantic import BaseModel

from rag_engine import VectorlessIndex, ScoredChunk

# ─── Config ───────────────────────────────────────────────────────────────────

# Since main.py is now in backend/, we need to adjust paths
BASE_DIR = Path(__file__).parent.parent
BACKEND_DIR = Path(__file__).parent
# Move DATA_DIR to root to avoid triggering uvicorn --reload when saving index
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


INDEX_PATH = os.getenv("INDEX_PATH", str(DATA_DIR / "index.json"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "docs")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

TOP_K      = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
OVERLAP    = int(os.getenv("OVERLAP", "80"))
MODEL      = os.getenv("OLLAMA_MODEL", "deepseek-r1:1.5b")

# ─── Startup ──────────────────────────────────────────────────────────────────

index = VectorlessIndex(store_path=INDEX_PATH)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up lifespan...")
    if Path(INDEX_PATH).exists():
        print(f"Loading index from {INDEX_PATH}...")
        index.load(INDEX_PATH)
        print(f"Loaded index: {index.num_chunks} chunks from {index.num_docs} docs")
    else:
        print("No existing index found. Starting with empty index.")
    print("Application startup complete. Ready for requests.")
    yield
    print("Shutting down...")


app = FastAPI(title="Vectorless RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = BASE_DIR / "frontend"
print(f"Checking for frontend directory at: {FRONTEND_DIR}")
if FRONTEND_DIR.exists():
    print(f"Frontend directory found. Mounting /static and root endpoint.")
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
else:
    print(f"⚠️  WARNING: Frontend directory NOT found at {FRONTEND_DIR}")


# ─── Pydantic models ──────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K
    stream: bool = False

class URLIngestRequest(BaseModel):
    url: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int

class IngestResponse(BaseModel):
    message: str
    chunks_added: int

class IndexStats(BaseModel):
    num_docs: int
    num_chunks: int

# ─── Helpers ──────────────────────────────────────────────────────────────────

def chunks_to_context(scored: list[ScoredChunk]) -> str:
    parts = []
    for i, sc in enumerate(scored, 1):
        parts.append(
            f"[Source {i}: {sc.chunk.source}]\n{sc.chunk.text}"
        )
    return "\n\n---\n\n".join(parts)

def build_prompt(question: str, context: str) -> str:
    return f"""You are a helpful assistant. Answer the user's question using ONLY the provided context below. 
If the context doesn't contain enough information, say so clearly.
Cite source numbers like [Source 1] when referencing specific information.

<context>
{context}
</context>

Question: {question}

Answer:"""

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    index_html = FRONTEND_DIR / "index.html"
    print(f"Root hit. Looking for index at: {index_html}")
    if index_html.exists():
        return FileResponse(str(index_html))
    return {"message": "Vectorless RAG API", "docs": "/docs"}


@app.get("/visualizer")
async def visualizer():
    vis_html = BASE_DIR / "tree_visualizer.html"
    if vis_html.exists():
        return FileResponse(str(vis_html))
    return {"error": "Visualizer file not found"}


@app.get("/debug/index")
async def debug_index():
    return asdict(index._store)



@app.get("/health")
async def health():
    return {"status": "ok", "chunks": index.num_chunks, "docs": index.num_docs}


@app.get("/stats", response_model=IndexStats)
async def stats():
    return IndexStats(num_docs=index.num_docs, num_chunks=index.num_chunks)


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    allowed = {".txt", ".pdf", ".md", ".markdown"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    dest = UPLOAD_DIR / file.filename
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        n = index.add_document(str(dest), CHUNK_SIZE, OVERLAP)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(500, f"Indexing failed: {e}")

    return IngestResponse(message=f"Indexed {file.filename}", chunks_added=n)


@app.post("/ingest/url", response_model=IngestResponse)
async def ingest_url(req: URLIngestRequest):
    try:
        n = index.add_document(req.url, CHUNK_SIZE, OVERLAP)
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch/index URL: {e}")
    return IngestResponse(message=f"Indexed {req.url}", chunks_added=n)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if index.num_chunks == 0:
        raise HTTPException(400, "No documents indexed yet. Upload some documents first.")

    scored = index.search(req.question, top_k=req.top_k)
    if not scored:
        return QueryResponse(
            answer="No relevant content found in the indexed documents for your question.",
            sources=[],
            chunks_used=0,
        )

    context = chunks_to_context(scored)
    prompt = build_prompt(req.question, context)

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response['message']['content']
    except Exception as e:
        raise HTTPException(500, f"Ollama error: {e}. Make sure Ollama is running and model '{MODEL}' is pulled.")

    sources = [
        {
            "source": sc.chunk.source,
            "chunk_index": sc.chunk.chunk_index,
            "score": sc.score,
            "bm25_rank": sc.bm25_rank,
            "tfidf_rank": sc.tfidf_rank,
            "preview": sc.chunk.text[:200] + "..." if len(sc.chunk.text) > 200 else sc.chunk.text,
        }
        for sc in scored
    ]

    return QueryResponse(answer=answer, sources=sources, chunks_used=len(scored))


@app.delete("/index")
async def clear_index():
    global index
    index = VectorlessIndex(store_path=INDEX_PATH)
    if Path(INDEX_PATH).exists():
        Path(INDEX_PATH).unlink()
    # Remove uploaded files
    for f in UPLOAD_DIR.glob("*"):
        f.unlink()
    return {"message": "Index cleared"}

