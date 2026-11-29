"""Local hybrid SQLite RAG engine (FTS5 BM25 + L2-normalized vector similarity)."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

EmbedderFn = Callable[[str], list[float]]


@dataclass(frozen=True)
class RAGHit:
    """Retrieved document chunk with fused relevance score."""

    chunk_id: int
    source: str
    snippet: str
    score: float


def hash_trigram_embed(text: str, dim: int = 256) -> list[float]:
    """Zero-dependency offline embedding using signed character-trigram & word hashing.

    Runs in <1 ms on phones/Pi/laptops with zero external model RAM overhead.
    """
    vec = [0.0] * dim
    norm_text = " " + " ".join(text.lower().split()) + " "
    if len(norm_text.strip()) == 0:
        return vec

    tokens = norm_text.strip().split()
    features: list[str] = list(tokens)
    for idx in range(max(0, len(norm_text) - 2)):
        features.append(norm_text[idx : idx + 3])

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket_raw, sign_raw = struct.unpack("<II", digest)
        bucket = bucket_raw % dim
        sign = 1.0 if (sign_raw & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _pack_vec(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vec(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def chunk_text(text: str, *, chunk_chars: int = 600, overlap_chars: int = 100) -> list[str]:
    """Split text into overlapping chunks without breaking short paragraphs unnecessarily."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(100, chunk_chars - overlap_chars)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_chars)
        slice_txt = cleaned[start:end].strip()
        if slice_txt:
            chunks.append(slice_txt)
        if end >= len(cleaned):
            break
        start += step
    return chunks


class LocalRAGStore:
    """SQLite-backed hybrid RAG store combining FTS5 lexical matching and dense vectors."""

    def __init__(self, db_path: Path, *, embedder: EmbedderFn | None = None) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or hash_trigram_embed
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
                    content,
                    source,
                    content='rag_chunks',
                    content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS rag_ai AFTER INSERT ON rag_chunks BEGIN
                    INSERT INTO rag_fts(rowid, content, source) VALUES (new.id, new.content, new.source);
                END;
                CREATE TRIGGER IF NOT EXISTS rag_ad AFTER DELETE ON rag_chunks BEGIN
                    INSERT INTO rag_fts(rag_fts, rowid, content, source) VALUES ('delete', old.id, old.content, old.source);
                END;
                """
            )

    def ingest_text(self, source: str, content: str, *, replace_source: bool = True) -> int:
        """Chunk, embed, and store text in SQLite. Returns number of chunks added."""
        chunks = chunk_text(content)
        with self._connect() as conn:
            if replace_source:
                conn.execute("DELETE FROM rag_chunks WHERE source = ?", (source,))
            for idx, chunk in enumerate(chunks):
                vec = self.embedder(chunk)
                conn.execute(
                    "INSERT INTO rag_chunks(source, chunk_index, content, embedding) VALUES (?, ?, ?, ?)",
                    (source, idx, chunk, _pack_vec(vec)),
                )
        return len(chunks)

    def ingest_path(self, path: Path) -> int:
        """Ingest a file or directory of .txt, .md, .json, .csv, or .pdf files."""
        total = 0
        files: Iterable[Path] = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for file_path in files:
            suffix = file_path.suffix.lower()
            if suffix in {".txt", ".md", ".markdown", ".json", ".csv", ".py", ".ino"}:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
                total += self.ingest_text(str(file_path), text)
            elif suffix == ".pdf":
                text = self._read_pdf(file_path)
                if text:
                    total += self.ingest_text(str(file_path), text)
        return total

    @staticmethod
    def _read_pdf(path: Path) -> str:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except ImportError:
            return ""

    def search(self, query: str, *, top_k: int = 3) -> list[RAGHit]:
        """Hybrid search fusing FTS5 rank and cosine vector similarity via RRF."""
        clean_q = query.strip()
        if not clean_q:
            return []

        stopwords = {"a", "an", "and", "are", "docs", "find", "for", "from", "how", "in", "is", "look", "my", "notes", "of", "on", "search", "the", "to", "up", "what"}
        tokens = ["".join(ch for ch in tok.lower() if ch.isalnum()) for tok in clean_q.split()]
        content_terms = [t for t in tokens if len(t) >= 2 and t not in stopwords]
        effective_query = " ".join(content_terms) if content_terms else clean_q

        q_vec = self.embedder(effective_query)
        fts_ranks: dict[int, int] = {}
        vec_scores: list[tuple[int, str, str, float]] = []

        fts_terms = content_terms or [t for t in tokens if len(t) >= 2]

        with self._connect() as conn:
            if fts_terms:
                fts_expr = " OR ".join(f'"{t}"' for t in fts_terms[:8])
                try:
                    rows = conn.execute(
                        "SELECT rowid, bm25(rag_fts) AS rank FROM rag_fts WHERE rag_fts MATCH ? ORDER BY rank LIMIT ?",
                        (fts_expr, max(10, top_k * 4)),
                    ).fetchall()
                    for pos, row in enumerate(rows, start=1):
                        fts_ranks[int(row["rowid"])] = pos
                except sqlite3.OperationalError:
                    pass

            all_rows = conn.execute("SELECT id, source, content, embedding FROM rag_chunks").fetchall()
            for row in all_rows:
                sim = _cosine(q_vec, _unpack_vec(row["embedding"]))
                vec_scores.append((int(row["id"]), str(row["source"]), str(row["content"]), sim))

        vec_scores.sort(key=lambda item: item[3], reverse=True)
        vec_ranks = {cid: pos for pos, (cid, _, _, _) in enumerate(vec_scores, start=1)}
        meta = {cid: (src, txt, sim) for cid, src, txt, sim in vec_scores}

        fused: list[RAGHit] = []
        for cid, (src, txt, sim) in meta.items():
            rrf = 1.0 / (40 + vec_ranks[cid])
            if cid in fts_ranks:
                rrf += 1.2 / (40 + fts_ranks[cid])
            # Only return relevant hits if either lexical overlap or meaningful cosine match exists
            if cid in fts_ranks or sim > 0.08:
                fused.append(RAGHit(chunk_id=cid, source=src, snippet=txt, score=round(rrf + max(0.0, sim) * 0.25, 4)))

        fused.sort(key=lambda h: h.score, reverse=True)
        return fused[:top_k]

    def count_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM rag_chunks").fetchone()
            return int(row["cnt"]) if row else 0
