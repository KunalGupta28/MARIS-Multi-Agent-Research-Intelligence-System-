"""Pydantic request/response schemas for the MARIS REST API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ResearchFilterRequest(BaseModel):
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    author: Optional[str] = None
    category: Optional[str] = None
    section: Optional[str] = None


class StartResearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="Research question or topic")
    metadata_filter: Optional[ResearchFilterRequest] = None
    use_reranker: bool = False
    enable_verification: bool = True
    enable_comparison: bool = True


class JobStatusResponse(BaseModel):
    research_id: str
    query: str
    status: str
    current_node: str = ""
    progress: float = 0.0
    message: str = ""
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ResearchReportResponse(BaseModel):
    research_id: str
    query: str
    status: str
    literature_review: str
    paper_ids: list[str] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_sec: float = 0.0


class EvidenceResponse(BaseModel):
    research_id: str
    total_claims: int
    supported: int
    partially_supported: int
    contradicted: int
    insufficient_evidence: int
    claim_support_rate: float
    invalid_citation_rate: float
    claims: list[dict[str, Any]] = Field(default_factory=list)


class ComparisonResponse(BaseModel):
    research_id: str
    paper_count: int
    comparisons: list[dict[str, Any]] = Field(default_factory=list)


class PaperDetailResponse(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: str = ""
    primary_category: str = ""
    pdf_url: str = ""
    chunk_count: int = 0
    citations: list[dict[str, Any]] = Field(default_factory=list)


class SystemMetricsResponse(BaseModel):
    papers: int
    chunks: int
    citations: int
    sessions: int
    claims_verified: int
    claims_supported: int
    circuit_breakers: dict[str, str] = Field(default_factory=dict)
