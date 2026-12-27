"""
MARIS Graph — LangGraph StateGraph orchestration with checkpointing & recovery.

Pipeline topology:
    START → planner → retriever → [conditional] → extractor → comparator → synthesizer → verifier → END
               ↑                      |                                        │
               └──── retry_gate ──────┘                              [error] ──┴→ error_handler → END
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.agents.comparison import comparison_node
from src.agents.nodes import (
    extractor_node,
    planner_node,
    retriever_node,
    synthesizer_node,
)
from src.agents.state import AgentStatus, ResearchState
from src.agents.verifier import verifier_node
from src.storage.database import MARISDatabase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphConfig:
    """Configuration parameters for the MARIS research graph."""

    min_chunks_threshold: int = 3
    """Minimum retrieved chunks required before proceeding to extraction."""

    max_iterations: int = 3
    """Maximum retry iterations before forcing the pipeline to proceed."""


_DEFAULT_CONFIG = GraphConfig()


def _should_retry_retrieval(state: ResearchState) -> str:
    """Conditional edge: retry retrieval if too few chunks and budget remains."""
    config = _DEFAULT_CONFIG
    if (
        len(state.retrieved_chunks) < config.min_chunks_threshold
        and state.iteration_count < config.max_iterations
    ):
        logger.info(
            f"[Router] Too few chunks ({len(state.retrieved_chunks)}/{config.min_chunks_threshold}), "
            f"retry {state.iteration_count + 1}/{state.max_iterations}"
        )
        return "retry"
    return "proceed"


def _after_synthesizer(state: ResearchState) -> str:
    """Route to error_handler if synthesis failed, otherwise verify claims."""
    if state.failed_node == "synthesizer":
        return "error"
    return "verify"


def _increment_iteration(state: ResearchState) -> dict[str, Any]:
    """Increment the iteration counter before retrying."""
    return {"iteration_count": state.iteration_count + 1}


def error_handler_node(state: ResearchState) -> dict[str, Any]:
    """Graceful error recovery node that summarizes failures without crashing."""
    err_summary = "; ".join(state.errors[-3:]) if state.errors else "Unknown pipeline error"
    logger.error(f"[ErrorHandler] Triggered from '{state.failed_node}': {err_summary}")
    return {
        "agent_trace": [
            AgentStatus(
                node_name="ErrorHandler",
                status="recovered",
                message=f"Gracefully handled error from {state.failed_node or 'pipeline'}: {err_summary[:180]}",
            )
        ],
        "current_step": "complete",
    }


def build_research_graph() -> StateGraph:
    """Construct the MARIS multi-agent StateGraph."""
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("retry_gate", _increment_iteration)
    graph.add_node("extractor", extractor_node)
    graph.add_node("comparator", comparison_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("error_handler", error_handler_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")

    graph.add_conditional_edges(
        "retriever",
        _should_retry_retrieval,
        {
            "retry": "retry_gate",
            "proceed": "extractor",
        },
    )

    graph.add_edge("retry_gate", "planner")
    graph.add_edge("extractor", "comparator")
    graph.add_edge("comparator", "synthesizer")

    graph.add_conditional_edges(
        "synthesizer",
        _after_synthesizer,
        {
            "verify": "verifier",
            "error": "error_handler",
        },
    )

    graph.add_edge("verifier", END)
    graph.add_edge("error_handler", END)

    return graph


def compile_graph(with_checkpointer: bool = False):
    """Build and compile the research graph (optionally with MemorySaver checkpointer)."""
    graph = build_research_graph()
    if with_checkpointer:
        return graph.compile(checkpointer=MemorySaver())
    return graph.compile()


def merge_state(current_state: dict, update: dict) -> dict:
    """Merge a partial state update into the current state following LangGraph reducer logic."""
    list_keys = (
        "sub_queries",
        "executed_queries",
        "retrieved_chunks",
        "papers_found",
        "extracted_facts",
        "agent_trace",
        "errors",
    )
    for key, value in update.items():
        if key in list_keys:
            if key not in current_state or current_state[key] is None:
                current_state[key] = []
            merged = current_state[key] + list(value)

            if key == "retrieved_chunks":
                seen = set()
                deduped = []
                for item in merged:
                    cid = item.chunk_id if hasattr(item, "chunk_id") else item.get("chunk_id", id(item))
                    if cid not in seen:
                        seen.add(cid)
                        deduped.append(item)
                merged = deduped
            elif key == "extracted_facts":
                seen = set()
                deduped = []
                for item in merged:
                    pid = item.paper_id if hasattr(item, "paper_id") else item.get("paper_id", id(item))
                    if pid not in seen:
                        seen.add(pid)
                        deduped.append(item)
                merged = deduped
            elif key in ("papers_found", "executed_queries"):
                seen = set()
                deduped = []
                for item in merged:
                    if item not in seen:
                        seen.add(item)
                        deduped.append(item)
                merged = deduped

            current_state[key] = merged
        else:
            current_state[key] = value
    return current_state


class ResearchRunner:
    """High-level runner for executing research queries with checkpointing & telemetry."""

    def __init__(self, with_checkpointer: bool = True):
        self.with_checkpointer = with_checkpointer
        self.graph = compile_graph(with_checkpointer=with_checkpointer)
        self.db = MARISDatabase()

    def _run_config(self, session_id: str) -> dict | None:
        if self.with_checkpointer:
            return {"configurable": {"thread_id": session_id}}
        return None

    def _persist_final(self, session_id: str, final: ResearchState, elapsed: float) -> None:
        """Persist session output and telemetry cleanly into SQLite."""
        self.db.update_session(
            session_id=session_id,
            literature_review=final.literature_review,
            paper_ids=final.papers_found,
            status="failed" if final.failed_node else "completed",
            total_tokens=final.total_tokens_used,
            total_cost_usd=final.total_cost_usd,
            latency_sec=round(elapsed, 3),
        )
        if final.extracted_facts:
            self.db.save_extracted_facts(
                session_id, [f.model_dump() for f in final.extracted_facts]
            )
        if final.verified_claims:
            self.db.save_claim_verifications(session_id, final.verified_claims)
        if final.paper_comparisons:
            self.db.save_paper_comparisons(session_id, final.paper_comparisons)

    def run(
        self,
        query: str,
        session_id: Optional[str] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        metadata_filter: Optional[dict] = None,
        use_reranker: bool = False,
        enable_verification: bool = True,
        enable_comparison: bool = True,
    ) -> ResearchState:
        """Execute a full research pipeline for a query."""
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]

        self.db.create_session(session_id=session_id, query=query)
        logger.info(f"Starting research run [{session_id}]: '{query}'")
        t0 = time.perf_counter()

        initial_state = ResearchState(
            research_query=query,
            session_id=session_id,
            metadata_filter=metadata_filter or {},
            use_reranker=use_reranker,
            enable_verification=enable_verification,
            enable_comparison=enable_comparison,
        )

        state_dict = initial_state.model_dump()
        config = self._run_config(session_id)
        stream_iter = self.graph.stream(state_dict, config=config) if config else self.graph.stream(state_dict)

        for step_output in stream_iter:
            for node_name, state_update in step_output.items():
                logger.info(f"Completed node: {node_name}")
                state_dict = merge_state(state_dict, state_update)

                if on_status and "agent_trace" in state_update:
                    for trace in state_update["agent_trace"]:
                        if isinstance(trace, dict):
                            on_status(trace.get("node_name", node_name), trace.get("message", ""))
                        else:
                            on_status(trace.node_name, trace.message)

        elapsed = time.perf_counter() - t0
        final = ResearchState(**state_dict)
        self._persist_final(session_id, final, elapsed)

        logger.info(
            f"Research run [{session_id}] completed in {elapsed:.2f}s. "
            f"Papers: {len(final.papers_found)}, Review: {len(final.literature_review)} chars, "
            f"Tokens: {final.total_tokens_used}, Cost: ${final.total_cost_usd:.4f}"
        )
        return final

    def run_streaming(
        self,
        query: str,
        session_id: Optional[str] = None,
        metadata_filter: Optional[dict] = None,
        use_reranker: bool = False,
        enable_verification: bool = True,
        enable_comparison: bool = True,
    ):
        """Execute research pipeline with streaming output for Streamlit."""
        if session_id is None:
            session_id = str(uuid.uuid4())[:8]

        self.db.create_session(session_id=session_id, query=query)
        t0 = time.perf_counter()

        initial_state = ResearchState(
            research_query=query,
            session_id=session_id,
            metadata_filter=metadata_filter or {},
            use_reranker=use_reranker,
            enable_verification=enable_verification,
            enable_comparison=enable_comparison,
        )

        state_dict = initial_state.model_dump()
        config = self._run_config(session_id)
        stream_iter = self.graph.stream(state_dict, config=config) if config else self.graph.stream(state_dict)

        for step_output in stream_iter:
            for node_name, state_update in step_output.items():
                state_dict = merge_state(state_dict, state_update)
                if "agent_trace" in state_update:
                    for trace in state_update["agent_trace"]:
                        if isinstance(trace, dict):
                            yield (trace.get("node_name", node_name), trace.get("message", ""))
                        else:
                            yield (trace.node_name, trace.message)

        elapsed = time.perf_counter() - t0
        final = ResearchState(**state_dict)
        self._persist_final(session_id, final, elapsed)
        yield ("__result__", final)
