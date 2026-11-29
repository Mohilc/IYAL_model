"""Persistent SQLite long-term user memory and token-budgeted conversation summarizer."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from edge_ai.backends.base import LLMBackend
from edge_ai.prompts import MEMORY_SUMMARIZER_PROMPT


def estimate_tokens(text: str) -> int:
    """Fast heuristic (~4 chars per token) with zero tokenizer latency."""
    return max(1, (len(text) + 3) // 4)


class MemoryStore:
    """Stores durable user facts and rolling conversation summaries in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS user_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS session_summaries (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def save_fact(self, key: str, value: str) -> None:
        clean_k = key.strip().lower().replace(" ", "_")[:64]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_facts(key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP
                """,
                (clean_k, value.strip()),
            )

    def get_fact(self, key: str) -> str | None:
        clean_k = key.strip().lower().replace(" ", "_")[:64]
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_facts WHERE key = ?", (clean_k,)).fetchone()
            return str(row["value"]) if row else None

    def list_facts(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM user_facts ORDER BY updated_at DESC").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversation_turns(session_id, role, content, tokens) VALUES (?, ?, ?, ?)",
                (session_id, role, content, estimate_tokens(content)),
            )

    def get_summary(self, session_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT summary FROM session_summaries WHERE session_id = ?", (session_id,)).fetchone()
            return str(row["summary"]) if row else None

    def get_recent_turns(self, session_id: str, *, max_tokens: int = 1800) -> list[dict[str, str]]:
        """Return newest turns fitting inside `max_tokens`, oldest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, tokens FROM conversation_turns WHERE session_id = ? ORDER BY id DESC",
                (session_id,),
            ).fetchall()

        selected: list[dict[str, str]] = []
        used = 0
        for row in rows:
            tok = int(row["tokens"])
            if selected and used + tok > max_tokens:
                break
            selected.append({"role": str(row["role"]), "content": str(row["content"])})
            used += tok
        selected.reverse()
        return selected

    def maybe_summarize(
        self,
        session_id: str,
        *,
        backend: LLMBackend | None = None,
        trigger_tokens: int = 2600,
        keep_recent: int = 4,
    ) -> str | None:
        """Compress older turns into an <80-word summary once context grows past threshold."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, tokens FROM conversation_turns WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        total_tokens = sum(int(r["tokens"]) for r in rows)
        if total_tokens <= trigger_tokens or len(rows) <= keep_recent:
            return self.get_summary(session_id)

        to_compact = rows[:-keep_recent]
        prior_summary = self.get_summary(session_id)
        transcript = "\n".join(f"{r['role'].upper()}: {r['content']}" for r in to_compact)
        if prior_summary:
            transcript = f"PREVIOUS_SUMMARY: {prior_summary}\n\n{transcript}"

        summary_text = self._summarize_text(transcript, backend=backend)
        last_compacted_id = int(to_compact[-1]["id"])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_summaries(session_id, summary, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary, updated_at=CURRENT_TIMESTAMP
                """,
                (session_id, summary_text),
            )
            conn.execute(
                "DELETE FROM conversation_turns WHERE session_id = ? AND id <= ?",
                (session_id, last_compacted_id),
            )
        return summary_text

    @staticmethod
    def _summarize_text(transcript: str, *, backend: LLMBackend | None = None) -> str:
        if backend is not None and getattr(backend, "name", "") != "mock" and backend.is_available():
            try:
                res = backend.generate(
                    [
                        {"role": "system", "content": MEMORY_SUMMARIZER_PROMPT},
                        {"role": "user", "content": transcript[:4000]},
                    ],
                    temperature=0.0,
                    max_tokens=120,
                )
                words = res.text.strip().split()
                if words:
                    return " ".join(words[:80])
            except Exception:
                pass

        # Deterministic extractive <80-word fallback (zero lag, works offline)
        lines = [line.strip() for line in transcript.splitlines() if line.strip()]
        snippet = " | ".join(lines[-4:])
        words = snippet.split()
        return " ".join(words[:75])
