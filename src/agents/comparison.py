"""
MARIS Research Comparison & Knowledge Discovery Engine.

Builds structured, passage-linked comparisons across retrieved papers:
    - PaperComparison Pydantic schema
    - Chronological research timeline
    - Markdown comparative matrix
    - Open research questions & limitations summary
    - Potential conflicting signals / trade-offs
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.agents.state import AgentStatus, ExtractedFact, ResearchState, RetrievedChunk
from src.storage.database import MARISDatabase

logger = logging.getLogger(__name__)


class PaperComparison(BaseModel):
    """Structured per-paper comparison row linked back to source passage IDs."""

    paper_id: str = Field(description="arXiv paper ID")
    title: str = Field(default="", description="Paper title")
    published_year: int | None = Field(default=None, description="4-digit publication year")
    research_problem: str = Field(default="", description="Core research problem addressed")
    methodology: str = Field(default="", description="Primary method/architecture")
    dataset: list[str] = Field(default_factory=list, description="Datasets / benchmarks evaluated")
    evaluation_metrics: list[str] = Field(default_factory=list, description="Metrics reported")
    reported_results: list[str] = Field(default_factory=list, description="Key reported results")
    limitations: list[str] = Field(default_factory=list, description="Known limitations")
    future_work: list[str] = Field(default_factory=list, description="Open questions / future work")
    evidence_chunk_ids: list[str] = Field(default_factory=list, description="Linked chunk IDs for provenance")


def build_paper_comparisons(
    facts: list[ExtractedFact],
    chunks: list[RetrievedChunk],
    db: Optional[MARISDatabase] = None,
) -> list[PaperComparison]:
    """Convert ExtractedFact records into provenance-linked PaperComparison objects."""
    chunks_by_paper: dict[str, list[str]] = {}
    for ch in chunks:
        if ch.paper_id and ch.chunk_id:
            chunks_by_paper.setdefault(ch.paper_id, []).append(ch.chunk_id)

    comparisons: list[PaperComparison] = []
    for fact in facts:
        year: int | None = None
        title = fact.title
        if db is not None:
            row = db.get_paper(fact.paper_id)
            if row:
                title = row.get("title") or title
                pub = row.get("published_date") or ""
                if len(pub) >= 4 and pub[:4].isdigit():
                    year = int(pub[:4])

        metrics: list[str] = []
        for bm in fact.benchmarks or []:
            mname = bm.get("metric_name", "")
            val = bm.get("value", "")
            if mname:
                metrics.append(f"{mname}: {val}" if val else mname)

        evidence_ids = fact.evidence_chunk_ids or chunks_by_paper.get(fact.paper_id, [])[:3]

        comparisons.append(
            PaperComparison(
                paper_id=fact.paper_id,
                title=title,
                published_year=year,
                research_problem=fact.problem_statement,
                methodology=", ".join(fact.methods) if fact.methods else "Not specified",
                dataset=fact.datasets,
                evaluation_metrics=metrics,
                reported_results=fact.key_results,
                limitations=fact.limitations,
                future_work=[],
                evidence_chunk_ids=evidence_ids,
            )
        )

    # Sort chronologically (unknown years last)
    comparisons.sort(key=lambda c: (c.published_year is None, c.published_year or 9999, c.paper_id))
    return comparisons


def _cell(text: str, max_len: int = 80) -> str:
    clean = (text or "—").replace("\n", " ").replace("|", "\\|").strip()
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def render_comparison_markdown(comparisons: list[PaperComparison]) -> str:
    """Render chronological timeline, structured comparison table, and open limitations."""
    if not comparisons:
        return ""

    lines: list[str] = ["### Research Comparison Matrix", ""]
    lines.append("| Year | Paper | Methodology | Datasets | Key Results | Limitations | Evidence |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for c in comparisons:
        year_str = str(c.published_year) if c.published_year else "N/A"
        paper_label = f"[{c.paper_id}](https://arxiv.org/abs/{c.paper_id}) {_cell(c.title, 40)}"
        ev = ", ".join(f"`{cid[:6]}`" for cid in c.evidence_chunk_ids[:2]) or "—"
        lines.append(
            f"| {year_str} | {paper_label} | {_cell(c.methodology, 45)} | "
            f"{_cell(', '.join(c.dataset), 35)} | {_cell('; '.join(c.reported_results), 55)} | "
            f"{_cell('; '.join(c.limitations), 45)} | {ev} |"
        )

    # Timeline grouped by year
    dated = [c for c in comparisons if c.published_year is not None]
    if dated:
        lines.extend(["", "### Chronological Research Timeline", ""])
        for c in dated:
            lines.append(f"- **{c.published_year}** — `{c.paper_id}`: {_cell(c.title, 90)} (*{_cell(c.methodology, 50)}*)")

    # Open limitations / gaps
    all_lims = [(c.paper_id, lim) for c in comparisons for lim in c.limitations if lim]
    if all_lims:
        lines.extend(["", "### Key Reported Limitations & Open Problems", ""])
        for pid, lim in all_lims[:10]:
            lines.append(f"- **`{pid}`**: {lim}")

    return "\n".join(lines)


def comparison_node(state: ResearchState) -> dict[str, Any]:
    """LangGraph node: generate structured cross-paper comparison & timeline."""
    if not state.enable_comparison or not state.extracted_facts:
        return {
            "paper_comparisons": [],
            "comparison_markdown": "",
            "agent_trace": [
                AgentStatus(
                    node_name="Comparator",
                    status="completed",
                    message="Comparison skipped (no extracted facts or disabled).",
                )
            ],
            "current_step": "synthesizer",
        }

    db = MARISDatabase()
    comparisons = build_paper_comparisons(
        facts=state.extracted_facts,
        chunks=state.retrieved_chunks,
        db=db,
    )
    serialized = [c.model_dump() for c in comparisons]
    md = render_comparison_markdown(comparisons)

    if state.session_id and serialized:
        try:
            db.save_paper_comparisons(state.session_id, serialized)
        except Exception as e:
            logger.warning(f"[Comparator] Failed to persist comparisons: {e}")

    return {
        "paper_comparisons": serialized,
        "comparison_markdown": md,
        "agent_trace": [
            AgentStatus(
                node_name="Comparator",
                status="completed",
                message=f"Built comparison matrix for {len(comparisons)} papers.",
            )
        ],
        "current_step": "synthesizer",
    }
