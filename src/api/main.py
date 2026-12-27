"""
MARIS FastAPI Backend — Production-oriented REST API.

Endpoints:
    GET  /health
    POST /api/research
    GET  /api/research/{research_id}
    GET  /api/research/{research_id}/status
    GET  /api/research/{research_id}/report
    GET  /api/research/{research_id}/evidence
    GET  /api/research/{research_id}/comparison
    GET  /api/papers
    GET  /api/papers/{paper_id}
    GET  /api/metrics
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from src.agents.llm import get_circuit_breaker
from src.api.jobs import BackgroundJobManager
from src.api.schemas import (
    ComparisonResponse,
    EvidenceResponse,
    JobStatusResponse,
    PaperDetailResponse,
    ResearchReportResponse,
    StartResearchRequest,
    SystemMetricsResponse,
)
from src.storage.database import MARISDatabase

app = FastAPI(
    title="MARIS API",
    description="Multi-Agent Research Intelligence System — Grounded Literature Synthesis & Evidence Verification",
    version="0.2.0",
)

db = MARISDatabase()
job_manager = BackgroundJobManager(max_workers=2, db=db)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "maris-api", "version": "0.2.0"}


@app.post("/api/research", response_model=JobStatusResponse, status_code=202)
def start_research(payload: StartResearchRequest) -> JobStatusResponse:
    md_filter = payload.metadata_filter.model_dump(exclude_none=True) if payload.metadata_filter else None
    job_id = job_manager.submit_research(
        query=payload.query,
        metadata_filter=md_filter,
        use_reranker=payload.use_reranker,
        enable_verification=payload.enable_verification,
        enable_comparison=payload.enable_comparison,
    )
    job = db.get_job(job_id) or {}
    return JobStatusResponse(
        research_id=job_id,
        query=payload.query,
        status=job.get("status", "queued"),
        current_node=job.get("current_node", ""),
        progress=job.get("progress", 0.0),
        message="Research job queued.",
        created_at=job.get("created_at"),
        updated_at=job.get("updated_at"),
    )


@app.get("/api/research/{research_id}/status", response_model=JobStatusResponse)
def get_research_status(research_id: str) -> JobStatusResponse:
    job = job_manager.get_status(research_id)
    if not job:
        session = db.get_session(research_id)
        if not session:
            raise HTTPException(status_code=404, detail="Research job not found")
        return JobStatusResponse(
            research_id=research_id,
            query=session["query"],
            status=session.get("status", "completed"),
            current_node="Complete",
            progress=1.0 if session.get("status") == "completed" else 0.0,
            message="Loaded from session history.",
            created_at=session.get("created_at"),
            updated_at=session.get("updated_at"),
        )
    return JobStatusResponse(
        research_id=job["job_id"],
        query=job["query"],
        status=job["status"],
        current_node=job.get("current_node", ""),
        progress=job.get("progress", 0.0),
        message=job.get("message", ""),
        error=job.get("error"),
        created_at=job.get("created_at"),
        updated_at=job.get("updated_at"),
    )


@app.get("/api/research/{research_id}", response_model=ResearchReportResponse)
@app.get("/api/research/{research_id}/report", response_model=ResearchReportResponse)
def get_research_report(research_id: str) -> ResearchReportResponse:
    session = db.get_session(research_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    return ResearchReportResponse(
        research_id=research_id,
        query=session["query"],
        status=session.get("status", "active"),
        literature_review=session.get("literature_review") or "",
        paper_ids=session.get("paper_ids", []),
        total_tokens=int(session.get("total_tokens") or 0),
        total_cost_usd=float(session.get("total_cost_usd") or 0.0),
        latency_sec=float(session.get("latency_sec") or 0.0),
    )


@app.get("/api/research/{research_id}/evidence", response_model=EvidenceResponse)
def get_research_evidence(research_id: str) -> EvidenceResponse:
    session = db.get_session(research_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    claims = db.get_claim_verifications(research_id)
    total = len(claims)
    supported = sum(1 for c in claims if c.get("verdict") == "supported")
    partial = sum(1 for c in claims if c.get("verdict") == "partially_supported")
    contradicted = sum(1 for c in claims if c.get("verdict") == "contradicted")
    insufficient = sum(1 for c in claims if c.get("verdict") == "insufficient_evidence")
    invalid = sum(
        1 for c in claims if not (c.get("deterministic_checks") or {}).get("citations_exist_in_db", True)
    )
    return EvidenceResponse(
        research_id=research_id,
        total_claims=total,
        supported=supported,
        partially_supported=partial,
        contradicted=contradicted,
        insufficient_evidence=insufficient,
        claim_support_rate=round((supported + 0.5 * partial) / total, 4) if total else 0.0,
        invalid_citation_rate=round(invalid / total, 4) if total else 0.0,
        claims=claims,
    )


@app.get("/api/research/{research_id}/comparison", response_model=ComparisonResponse)
def get_research_comparison(research_id: str) -> ComparisonResponse:
    session = db.get_session(research_id)
    if not session:
        raise HTTPException(status_code=404, detail="Research session not found")
    comps = db.get_paper_comparisons(research_id)
    return ComparisonResponse(
        research_id=research_id,
        paper_count=len(comps),
        comparisons=comps,
    )


@app.get("/api/papers")
def list_papers(limit: int = Query(default=50, ge=1, le=500)) -> dict:
    papers = db.get_all_papers()[:limit]
    return {"count": len(papers), "papers": papers}


@app.get("/api/papers/{paper_id}", response_model=PaperDetailResponse)
def get_paper(paper_id: str) -> PaperDetailResponse:
    paper = db.get_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    citations = db.get_citations_for_paper(paper_id)
    return PaperDetailResponse(
        arxiv_id=paper["arxiv_id"],
        title=paper["title"],
        authors=paper.get("authors", []),
        abstract=paper.get("abstract") or "",
        published_date=paper.get("published_date") or "",
        primary_category=paper.get("primary_category") or "",
        pdf_url=paper.get("pdf_url") or "",
        chunk_count=int(paper.get("chunk_count") or 0),
        citations=citations,
    )


@app.get("/api/metrics", response_model=SystemMetricsResponse)
def get_system_metrics() -> SystemMetricsResponse:
    stats = db.get_stats()
    breaker = get_circuit_breaker()
    return SystemMetricsResponse(
        **stats,
        circuit_breakers={
            "groq": breaker.status("groq"),
            "openai": breaker.status("openai"),
        },
    )
