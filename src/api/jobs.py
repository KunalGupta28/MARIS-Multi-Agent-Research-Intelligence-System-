"""
MARIS Background Job Runner — Async execution for research tasks.

Runs LangGraph research sessions in a managed ThreadPoolExecutor with persistent
status stored in SQLite (`jobs` table), so clients can submit a task, leave, and
poll `/api/research/{id}/status` later. Designed as a clean interface that can be
swapped to Celery + Redis in multi-node production deployments.
"""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from src.storage.database import MARISDatabase

logger = logging.getLogger(__name__)

_PROGRESS_MAP = {
    "Planner": 0.15,
    "Retriever": 0.40,
    "Extractor": 0.62,
    "Comparator": 0.72,
    "Synthesizer": 0.85,
    "Verifier": 0.95,
    "ErrorHandler": 1.0,
}


class BackgroundJobManager:
    """Thread-pool background worker backed by SQLite job state."""

    def __init__(self, max_workers: int = 2, db: Optional[MARISDatabase] = None):
        self.db = db or MARISDatabase()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="maris-worker")

    def submit_research(
        self,
        query: str,
        metadata_filter: Optional[dict[str, Any]] = None,
        use_reranker: bool = False,
        enable_verification: bool = True,
        enable_comparison: bool = True,
    ) -> str:
        """Create a job record and enqueue execution."""
        job_id = str(uuid.uuid4())[:12]
        options = {
            "metadata_filter": metadata_filter or {},
            "use_reranker": use_reranker,
            "enable_verification": enable_verification,
            "enable_comparison": enable_comparison,
        }
        self.db.create_job(job_id=job_id, query=query, options=options)
        self._executor.submit(self._run_job, job_id, query, options)
        return job_id

    def _run_job(self, job_id: str, query: str, options: dict[str, Any]) -> None:
        self.db.update_job(job_id, status="running", current_node="Planner", progress=0.05, message="Starting pipeline...")
        try:
            from src.agents.graph import ResearchRunner

            runner = ResearchRunner()

            def _on_status(node_name: str, message: str) -> None:
                self.db.update_job(
                    job_id,
                    status="running",
                    current_node=node_name,
                    progress=_PROGRESS_MAP.get(node_name, 0.5),
                    message=message,
                )

            final = runner.run(
                query=query,
                session_id=job_id,
                on_status=_on_status,
                metadata_filter=options.get("metadata_filter") or None,
                use_reranker=bool(options.get("use_reranker", False)),
                enable_verification=bool(options.get("enable_verification", True)),
                enable_comparison=bool(options.get("enable_comparison", True)),
            )

            status = "failed" if final.failed_node else "completed"
            self.db.update_job(
                job_id,
                status=status,
                current_node="Complete",
                progress=1.0,
                message=f"Finished with {len(final.papers_found)} papers and {len(final.verified_claims)} verified claims.",
                error="; ".join(final.errors) if final.failed_node else None,
            )
        except Exception as exc:
            logger.exception(f"[JobManager] Job {job_id} failed: {exc}")
            self.db.update_job(
                job_id,
                status="failed",
                progress=1.0,
                message="Pipeline execution failed.",
                error=str(exc),
            )

    def get_status(self, job_id: str) -> Optional[dict[str, Any]]:
        return self.db.get_job(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
