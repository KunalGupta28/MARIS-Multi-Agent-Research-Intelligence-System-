"""
MARIS Database — SQLite-backed storage for papers, citations, and workspace sessions.

This module provides a lightweight, zero-overhead persistence layer using Python's
built-in sqlite3. No Docker or external database servers are required.

Thread safety: Each call creates a short-lived connection (safe for Streamlit's
multi-threaded model). WAL mode is enabled for concurrent read performance.

Tables:
    papers       — Stores paper metadata (arXiv ID, title, authors, etc.)
    citations    — Directed citation edges between papers
    chunks       — Tracks which chunks were embedded (for deduplication)
    sessions     — Saved research workspace sessions
"""

from __future__ import annotations

import sqlite3
import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import get_settings

logger = logging.getLogger(__name__)

# ── Schema Definitions ───────────────────────────────────────────────
# All queries use parameterized placeholders (?), providing protection
# against SQL injection by design.

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    authors         TEXT NOT NULL,       -- JSON array of author names
    abstract        TEXT,
    published_date  TEXT,
    primary_category TEXT,
    pdf_url         TEXT,
    pdf_local_path  TEXT,               -- local file path after download
    ingested_at     TEXT NOT NULL DEFAULT (datetime('now')),
    chunk_count     INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS citations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_paper_id TEXT NOT NULL,       -- the paper that cites
    target_paper_id TEXT NOT NULL,       -- the paper being cited
    context         TEXT,               -- surrounding sentence where citation appeared
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(source_paper_id, target_paper_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,    -- deterministic hash of paper_id + chunk_index
    paper_id        TEXT NOT NULL,
    section         TEXT,               -- e.g. "Abstract", "Methods", "Results"
    page_number     INTEGER,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    embedded        INTEGER DEFAULT 0,  -- 1 if successfully embedded in Qdrant
    FOREIGN KEY (paper_id) REFERENCES papers(arxiv_id)
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    query           TEXT NOT NULL,
    status          TEXT DEFAULT 'active',  -- active | completed | failed | archived
    literature_review TEXT,             -- final generated markdown
    paper_ids       TEXT,               -- JSON array of paper IDs used
    total_tokens    INTEGER DEFAULT 0,
    total_cost_usd  REAL DEFAULT 0.0,
    latency_sec     REAL DEFAULT 0.0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS extracted_facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    paper_id        TEXT NOT NULL,
    fact_json       TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, paper_id)
);

CREATE TABLE IF NOT EXISTS claim_verifications (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    claim_id        TEXT NOT NULL,
    claim_text      TEXT NOT NULL,
    verdict         TEXT NOT NULL,      -- supported | partially_supported | contradicted | insufficient_evidence
    confidence      REAL DEFAULT 0.0,
    evidence_chunk_ids TEXT,            -- JSON array
    paper_ids       TEXT,               -- JSON array
    rationale       TEXT,
    corrected_claim TEXT,
    deterministic_checks TEXT,          -- JSON dict
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, claim_id)
);

CREATE TABLE IF NOT EXISTS paper_comparisons (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    paper_id        TEXT NOT NULL,
    comparison_json TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, paper_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    query           TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'queued', -- queued | running | completed | failed
    current_node    TEXT DEFAULT '',
    progress        REAL DEFAULT 0.0,
    message         TEXT DEFAULT '',
    error           TEXT,
    options_json    TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_citations_source ON citations(source_paper_id);
CREATE INDEX IF NOT EXISTS idx_citations_target ON citations(target_paper_id);
CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
CREATE INDEX IF NOT EXISTS idx_facts_session ON extracted_facts(session_id);
CREATE INDEX IF NOT EXISTS idx_claims_session ON claim_verifications(session_id);
CREATE INDEX IF NOT EXISTS idx_comparisons_session ON paper_comparisons(session_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""


class MARISDatabase:
    """
    Thread-safe SQLite database manager for MARIS.

    Each public method creates a short-lived connection via the ``_connect()``
    context manager, ensuring safe usage across Streamlit's multi-threaded
    execution model. WAL journaling is enabled for concurrent read performance.
    """

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            db_path = get_settings().get_sqlite_abs_path()
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connect(self):
        """
        Context manager that yields a short-lived SQLite connection.

        Ensures the connection is properly closed after use, preventing
        connection leaks in long-running Streamlit processes.
        """
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")  # better concurrent read performance
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _get_conn(self) -> sqlite3.Connection:
        """Create a new connection (legacy — prefer ``_connect()`` context manager)."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        """Initialize database schema and run lightweight column migrations."""
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Backfill new columns on existing sessions table safely
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            migrations = [
                ("total_tokens", "INTEGER DEFAULT 0"),
                ("total_cost_usd", "REAL DEFAULT 0.0"),
                ("latency_sec", "REAL DEFAULT 0.0"),
            ]
            for col, col_type in migrations:
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} {col_type}")

    def close(self) -> None:
        """Explicit cleanup (no-op for per-call connection model, but signals intent)."""
        pass  # Each method manages its own connection lifecycle

    # ── Papers ────────────────────────────────────────────────────

    def upsert_paper(
        self,
        arxiv_id: str,
        title: str,
        authors: list[str],
        abstract: str = "",
        published_date: str = "",
        primary_category: str = "",
        pdf_url: str = "",
        pdf_local_path: str = "",
    ) -> None:
        """Insert or update a paper record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (arxiv_id, title, authors, abstract, published_date,
                                    primary_category, pdf_url, pdf_local_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arxiv_id) DO UPDATE SET
                    title = excluded.title,
                    authors = excluded.authors,
                    abstract = excluded.abstract,
                    pdf_local_path = COALESCE(excluded.pdf_local_path, papers.pdf_local_path)
                """,
                (
                    arxiv_id,
                    title,
                    json.dumps(authors),
                    abstract,
                    published_date,
                    primary_category,
                    pdf_url,
                    pdf_local_path,
                ),
            )

    def get_paper(self, arxiv_id: str) -> Optional[dict]:
        """Retrieve a paper by arXiv ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,)
            ).fetchone()
            if row:
                d = dict(row)
                d["authors"] = json.loads(d["authors"])
                return d
            return None

    def get_all_papers(self) -> list[dict]:
        """Return all ingested papers."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY ingested_at DESC"
            ).fetchall()
            results = []
            for row in rows:
                d = dict(row)
                d["authors"] = json.loads(d["authors"])
                results.append(d)
            return results

    def get_paper_count(self) -> int:
        """Return the total number of papers in the database."""
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def update_chunk_count(self, arxiv_id: str, count: int) -> None:
        """Update the number of chunks generated for a paper."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE papers SET chunk_count = ? WHERE arxiv_id = ?",
                (count, arxiv_id),
            )

    # ── Chunks ────────────────────────────────────────────────────

    def insert_chunk(
        self,
        chunk_id: str,
        paper_id: str,
        section: str,
        page_number: int,
        chunk_index: int,
        text: str,
    ) -> None:
        """Store a text chunk for provenance tracking."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO chunks
                    (chunk_id, paper_id, section, page_number, chunk_index, text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chunk_id, paper_id, section, page_number, chunk_index, text),
            )

    def mark_chunk_embedded(self, chunk_id: str) -> None:
        """Mark a chunk as successfully embedded in the vector store."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE chunks SET embedded = 1 WHERE chunk_id = ?", (chunk_id,)
            )

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        """Retrieve a chunk by its ID with paper metadata for citation grounding."""
        rows = self.get_chunks_batch([chunk_id])
        return rows.get(chunk_id)

    def get_chunks_batch(self, chunk_ids: list[str]) -> dict[str, dict]:
        """Batch-retrieve chunks joined with paper metadata in a single SQL query."""
        if not chunk_ids:
            return {}
        unique_ids = list(dict.fromkeys(chunk_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT c.*, p.title, p.authors, p.published_date, p.primary_category, p.pdf_url
                FROM chunks c
                LEFT JOIN papers p ON c.paper_id = p.arxiv_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                unique_ids,
            ).fetchall()
            out: dict[str, dict] = {}
            for row in rows:
                d = dict(row)
                if d.get("authors"):
                    try:
                        d["authors"] = json.loads(d["authors"])
                    except (json.JSONDecodeError, TypeError):
                        d["authors"] = []
                else:
                    d["authors"] = []
                out[d["chunk_id"]] = d
            return out

    def get_papers_batch(self, arxiv_ids: list[str]) -> dict[str, dict]:
        """Batch-retrieve paper metadata in a single SQL query."""
        if not arxiv_ids:
            return {}
        unique_ids = list(dict.fromkeys(arxiv_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM papers WHERE arxiv_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            out: dict[str, dict] = {}
            for row in rows:
                d = dict(row)
                try:
                    d["authors"] = json.loads(d["authors"]) if d.get("authors") else []
                except (json.JSONDecodeError, TypeError):
                    d["authors"] = []
                out[d["arxiv_id"]] = d
            return out

    def get_chunk_count(self) -> int:
        """Return the total number of chunks in the database."""
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    # ── Citations ─────────────────────────────────────────────────

    def add_citation(
        self, source_paper_id: str, target_paper_id: str, context: str = ""
    ) -> None:
        """Record a citation edge from one paper to another."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO citations (source_paper_id, target_paper_id, context)
                VALUES (?, ?, ?)
                """,
                (source_paper_id, target_paper_id, context),
            )

    def get_citations_for_paper(self, arxiv_id: str) -> list[dict]:
        """Get all papers cited by a given paper."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, p.title as target_title
                FROM citations c
                LEFT JOIN papers p ON c.target_paper_id = p.arxiv_id
                WHERE c.source_paper_id = ?
                """,
                (arxiv_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_citation_graph(self) -> list[dict]:
        """Return all citation edges for graph visualization."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.source_paper_id, c.target_paper_id,
                       p1.title as source_title, p2.title as target_title
                FROM citations c
                LEFT JOIN papers p1 ON c.source_paper_id = p1.arxiv_id
                LEFT JOIN papers p2 ON c.target_paper_id = p2.arxiv_id
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Sessions ──────────────────────────────────────────────────

    def create_session(self, session_id: str, query: str) -> None:
        """Create a new research session."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, query, paper_ids)
                VALUES (?, ?, ?)
                """,
                (session_id, query, json.dumps([])),
            )

    def update_session(
        self,
        session_id: str,
        literature_review: Optional[str] = None,
        paper_ids: Optional[list[str]] = None,
        status: Optional[str] = None,
        total_tokens: Optional[int] = None,
        total_cost_usd: Optional[float] = None,
        latency_sec: Optional[float] = None,
    ) -> None:
        """Update a research session with results and telemetry."""
        updates = []
        params = []
        if literature_review is not None:
            updates.append("literature_review = ?")
            params.append(literature_review)
        if paper_ids is not None:
            updates.append("paper_ids = ?")
            params.append(json.dumps(paper_ids))
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if total_tokens is not None:
            updates.append("total_tokens = ?")
            params.append(total_tokens)
        if total_cost_usd is not None:
            updates.append("total_cost_usd = ?")
            params.append(total_cost_usd)
        if latency_sec is not None:
            updates.append("latency_sec = ?")
            params.append(latency_sec)
        updates.append("updated_at = datetime('now')")
        params.append(session_id)

        if updates:
            with self._connect() as conn:
                conn.execute(
                    f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?",
                    params,
                )

    def get_session(self, session_id: str) -> Optional[dict]:
        """Retrieve a session by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row:
                d = dict(row)
                d["paper_ids"] = json.loads(d["paper_ids"]) if d["paper_ids"] else []
                return d
            return None

    def get_recent_sessions(self, limit: int = 20) -> list[dict]:
        """Return the most recent research sessions."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            results = []
            for row in rows:
                d = dict(row)
                d["paper_ids"] = json.loads(d["paper_ids"]) if d["paper_ids"] else []
                results.append(d)
            return results

    # ── Extracted Facts, Claims & Comparisons ────────────────────

    def save_extracted_facts(self, session_id: str, facts: list[dict]) -> None:
        """Persist extracted facts for a research session."""
        with self._connect() as conn:
            for fact in facts:
                pid = fact.get("paper_id", "")
                if not pid:
                    continue
                conn.execute(
                    """
                    INSERT INTO extracted_facts (session_id, paper_id, fact_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id, paper_id) DO UPDATE SET
                        fact_json = excluded.fact_json
                    """,
                    (session_id, pid, json.dumps(fact)),
                )

    def get_extracted_facts(self, session_id: str) -> list[dict]:
        """Load persisted extracted facts for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT fact_json FROM extracted_facts WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
            return [json.loads(r["fact_json"]) for r in rows]

    def save_claim_verifications(self, session_id: str, claims: list[dict]) -> None:
        """Persist claim-level evidence verification records."""
        with self._connect() as conn:
            for c in claims:
                conn.execute(
                    """
                    INSERT INTO claim_verifications (
                        session_id, claim_id, claim_text, verdict, confidence,
                        evidence_chunk_ids, paper_ids, rationale, corrected_claim,
                        deterministic_checks
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, claim_id) DO UPDATE SET
                        claim_text = excluded.claim_text,
                        verdict = excluded.verdict,
                        confidence = excluded.confidence,
                        evidence_chunk_ids = excluded.evidence_chunk_ids,
                        paper_ids = excluded.paper_ids,
                        rationale = excluded.rationale,
                        corrected_claim = excluded.corrected_claim,
                        deterministic_checks = excluded.deterministic_checks
                    """,
                    (
                        session_id,
                        c.get("claim_id", ""),
                        c.get("claim_text", ""),
                        c.get("verdict", "insufficient_evidence"),
                        float(c.get("confidence", 0.0)),
                        json.dumps(c.get("evidence_chunk_ids", [])),
                        json.dumps(c.get("paper_ids", [])),
                        c.get("rationale", ""),
                        c.get("corrected_claim", ""),
                        json.dumps(c.get("deterministic_checks", {})),
                    ),
                )

    def get_claim_verifications(self, session_id: str) -> list[dict]:
        """Load claim-level verification records for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM claim_verifications WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["evidence_chunk_ids"] = json.loads(d["evidence_chunk_ids"] or "[]")
                d["paper_ids"] = json.loads(d["paper_ids"] or "[]")
                d["deterministic_checks"] = json.loads(d["deterministic_checks"] or "{}")
                results.append(d)
            return results

    def save_paper_comparisons(self, session_id: str, comparisons: list[dict]) -> None:
        """Persist structured paper comparison rows."""
        with self._connect() as conn:
            for comp in comparisons:
                pid = comp.get("paper_id", "")
                if not pid:
                    continue
                conn.execute(
                    """
                    INSERT INTO paper_comparisons (session_id, paper_id, comparison_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id, paper_id) DO UPDATE SET
                        comparison_json = excluded.comparison_json
                    """,
                    (session_id, pid, json.dumps(comp)),
                )

    def get_paper_comparisons(self, session_id: str) -> list[dict]:
        """Load structured paper comparisons for a session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT comparison_json FROM paper_comparisons WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
            return [json.loads(r["comparison_json"]) for r in rows]

    # ── Background Jobs (FastAPI) ────────────────────────────────

    def create_job(self, job_id: str, query: str, options: Optional[dict] = None) -> None:
        """Create a new background research job."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, query, status, options_json)
                VALUES (?, ?, 'queued', ?)
                """,
                (job_id, query, json.dumps(options or {})),
            )

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        current_node: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """Update job state for polling API clients."""
        updates = []
        params = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if current_node is not None:
            updates.append("current_node = ?")
            params.append(current_node)
        if progress is not None:
            updates.append("progress = ?")
            params.append(float(progress))
        if message is not None:
            updates.append("message = ?")
            params.append(message)
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        updates.append("updated_at = datetime('now')")
        params.append(job_id)

        with self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {', '.join(updates)} WHERE job_id = ?",
                params,
            )

    def get_job(self, job_id: str) -> Optional[dict]:
        """Fetch a single job by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row:
                d = dict(row)
                d["options"] = json.loads(d["options_json"]) if d.get("options_json") else {}
                return d
            return None

    def list_jobs(self, limit: int = 20) -> list[dict]:
        """List recent background jobs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["options"] = json.loads(d["options_json"]) if d.get("options_json") else {}
                results.append(d)
            return results

    # ── Stats ─────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return high-level database statistics."""
        with self._connect() as conn:
            papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            citations = conn.execute("SELECT COUNT(*) FROM citations").fetchone()[0]
            sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            claims = conn.execute("SELECT COUNT(*) FROM claim_verifications").fetchone()[0]
            supported = conn.execute(
                "SELECT COUNT(*) FROM claim_verifications WHERE verdict = 'supported'"
            ).fetchone()[0]
            return {
                "papers": papers,
                "chunks": chunks,
                "citations": citations,
                "sessions": sessions,
                "claims_verified": claims,
                "claims_supported": supported,
            }
