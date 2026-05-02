"""
Vectorless RAG Engine
Hybrid BM25 + TF-IDF retrieval with Reciprocal Rank Fusion (RRF)
No vector embeddings or external databases required.
"""

import re
import math
import json
import hashlib
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from typing import Optional


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str          # filename or URL
    text: str
    chunk_index: int


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_rank: int
    tfidf_rank: int


@dataclass
class IndexStore:
    chunks: dict[str, dict] = field(default_factory=dict)         # chunk_id → Chunk
    inverted_index: dict[str, list] = field(default_factory=dict)  # term → [chunk_ids]
    doc_lengths: dict[str, int] = field(default_factory=dict)      # chunk_id → len
    df: dict[str, int] = field(default_factory=dict)               # term → doc_freq
    tf_store: dict[str, dict] = field(default_factory=dict)        # chunk_id → {term: tf}
    total_chunks: int = 0
    avgdl: float = 0.0


# ─── Text utilities ────────────────────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","was","are","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","this","that","these","those","it","its","i","you","we",
    "they","he","she","as","if","so","no","not","than","then","when","where",
    "which","who","what","how","all","any","each","both","more","also","up",
    "about","into","through","during","before","after","above","below","between",
}

def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    tokens = text.split()
    tokens = [t.strip("'") for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return tokens


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


# ─── Document loaders ─────────────────────────────────────────────────────────

def load_txt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def load_markdown(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    # Strip markdown syntax
    text = re.sub(r"#{1,6}\s+", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    return text


def load_pdf(path: str) -> str:
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages.append(t)
        return "\n\n".join(pages)
    except ImportError:
        raise ImportError("Install pdfplumber: pip install pdfplumber")


def load_url(url: str) -> str:
    import urllib.request
    from html.parser import HTMLParser

    class TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.text = []
            self._skip = False

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "nav", "footer", "header"):
                self._skip = True

        def handle_endtag(self, tag):
            if tag in ("script", "style", "nav", "footer", "header"):
                self._skip = False

        def handle_data(self, data):
            if not self._skip and data.strip():
                self.text.append(data.strip())

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    parser = TextExtractor()
    parser.feed(html)
    return " ".join(parser.text)


def load_document(source: str) -> tuple[str, str]:
    """Returns (doc_id, raw_text). source is a file path or URL."""
    doc_id = hashlib.md5(source.encode()).hexdigest()[:10]
    if source.startswith("http://") or source.startswith("https://"):
        return doc_id, load_url(source)
    p = Path(source)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return doc_id, load_pdf(source)
    if ext in (".md", ".markdown"):
        return doc_id, load_markdown(source)
    return doc_id, load_txt(source)


# ─── Indexer ──────────────────────────────────────────────────────────────────

class VectorlessIndex:
    BM25_K1 = 1.5   # term-frequency saturation
    BM25_B  = 0.75  # length normalisation
    RRF_K   = 60    # RRF constant

    def __init__(self, store_path: Optional[str] = None):
        self.store_path = store_path
        self._store = IndexStore()

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_document(self, source: str, chunk_size: int = 400, overlap: int = 80) -> int:
        doc_id, raw = load_document(source)
        raw = re.sub(r"\s+", " ", raw).strip()
        texts = chunk_text(raw, chunk_size, overlap)

        added = 0
        for i, text in enumerate(texts):
            cid = f"{doc_id}_{i}"
            chunk = Chunk(id=cid, doc_id=doc_id, source=source, text=text, chunk_index=i)
            self._index_chunk(chunk)
            added += 1

        self._recalc_avgdl()
        if self.store_path:
            self.save(self.store_path)
        return added

    def _index_chunk(self, chunk: Chunk):
        tokens = tokenize(chunk.text)
        if not tokens:
            return

        self._store.chunks[chunk.id] = asdict(chunk)
        self._store.doc_lengths[chunk.id] = len(tokens)

        tf: dict[str, float] = {}
        freq: dict[str, int] = defaultdict(int)
        for t in tokens:
            freq[t] += 1
        for term, cnt in freq.items():
            tf[term] = cnt / len(tokens)
            if term not in self._store.inverted_index:
                self._store.inverted_index[term] = []
            if chunk.id not in self._store.inverted_index[term]:
                self._store.inverted_index[term].append(chunk.id)
            self._store.df[term] = self._store.df.get(term, 0) + 1

        self._store.tf_store[chunk.id] = tf
        self._store.total_chunks += 1

    def _recalc_avgdl(self):
        if self._store.doc_lengths:
            self._store.avgdl = sum(self._store.doc_lengths.values()) / len(self._store.doc_lengths)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _bm25_score(self, term: str, chunk_id: str) -> float:
        N = self._store.total_chunks
        df = self._store.df.get(term, 0)
        if df == 0:
            return 0.0
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

        tf_store = self._store.tf_store.get(chunk_id, {})
        raw_tf = tf_store.get(term, 0) * self._store.doc_lengths.get(chunk_id, 1)
        dl = self._store.doc_lengths.get(chunk_id, self._store.avgdl)
        norm_tf = (raw_tf * (self.BM25_K1 + 1)) / (
            raw_tf + self.BM25_K1 * (1 - self.BM25_B + self.BM25_B * dl / max(self._store.avgdl, 1))
        )
        return idf * norm_tf

    def _tfidf_score(self, term: str, chunk_id: str) -> float:
        N = self._store.total_chunks
        df = self._store.df.get(term, 0)
        if df == 0:
            return 0.0
        idf = math.log((N + 1) / (df + 1)) + 1
        tf = self._store.tf_store.get(chunk_id, {}).get(term, 0)
        return tf * idf

    def _rrf_merge(self, bm25_ranked: list[tuple], tfidf_ranked: list[tuple]) -> list[tuple]:
        """Reciprocal Rank Fusion — merges two ranked lists."""
        scores: dict[str, float] = defaultdict(float)
        bm25_pos = {cid: i+1 for i, (cid, _) in enumerate(bm25_ranked)}
        tfidf_pos = {cid: i+1 for i, (cid, _) in enumerate(tfidf_ranked)}

        all_ids = set(bm25_pos) | set(tfidf_pos)
        for cid in all_ids:
            r1 = bm25_pos.get(cid, len(bm25_ranked) + self.RRF_K)
            r2 = tfidf_pos.get(cid, len(tfidf_ranked) + self.RRF_K)
            scores[cid] = 1 / (self.RRF_K + r1) + 1 / (self.RRF_K + r2)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms or not self._store.chunks:
            return []

        # Gather candidate chunks
        candidates: set[str] = set()
        for term in terms:
            for cid in self._store.inverted_index.get(term, []):
                candidates.add(cid)

        if not candidates:
            return []

        # Score each candidate with both methods
        bm25_scores: dict[str, float] = {}
        tfidf_scores: dict[str, float] = {}

        for cid in candidates:
            bm25_scores[cid] = sum(self._bm25_score(t, cid) for t in terms)
            tfidf_scores[cid] = sum(self._tfidf_score(t, cid) for t in terms)

        bm25_ranked = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
        tfidf_ranked = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)

        bm25_pos = {cid: i+1 for i, (cid, _) in enumerate(bm25_ranked)}
        tfidf_pos = {cid: i+1 for i, (cid, _) in enumerate(tfidf_ranked)}

        rrf_ranked = self._rrf_merge(bm25_ranked, tfidf_ranked)[:top_k]

        results = []
        for cid, score in rrf_ranked:
            chunk_data = self._store.chunks[cid]
            chunk = Chunk(**chunk_data)
            results.append(ScoredChunk(
                chunk=chunk,
                score=round(score, 6),
                bm25_rank=bm25_pos.get(cid, 9999),
                tfidf_rank=tfidf_pos.get(cid, 9999),
            ))

        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        Path(path).write_text(json.dumps(asdict(self._store), indent=2))

    def load(self, path: str):
        data = json.loads(Path(path).read_text())
        self._store = IndexStore(**data)

    @property
    def num_chunks(self) -> int:
        return self._store.total_chunks

    @property
    def num_docs(self) -> int:
        doc_ids = {c["doc_id"] for c in self._store.chunks.values()}
        return len(doc_ids)
