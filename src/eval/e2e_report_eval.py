"""
MARIS End-to-End 10-Question Research Report Evaluation.

Runs 10 stratified research questions (2 each: single_topic, multi_paper_compare,
conflicting_findings, methodology_limitations, unanswerable) through the real
local-corpus pipeline:
    Retrieval (hybrid 0.7/0.3) -> Abstention Gate -> Extractor -> Comparator -> Synthesizer -> Verifier

Features:
    - `--artifacts-dir`: save artifacts separately per experiment version
    - `--skip-existing`: safely resume by skipping ONLY valid, completed artifacts
    - `--inter-query-delay`: configurable pause (seconds) between LLM-calling queries
    - Full `S / P / C / I / U` verdict accounting, verification coverage, and completion status
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.comparison import build_paper_comparisons, render_comparison_markdown
from src.agents.nodes import _get_deps, extractor_node, synthesizer_node
from src.agents.state import ResearchState, RetrievedChunk
from src.agents.verifier import verify_review_claims

ARTIFACTS_DIR = PROJECT_ROOT / "data" / "e2e_artifacts"

E2E_QUESTIONS: list[dict[str, Any]] = [
    # 1. Single-topic literature review (2)
    {
        "id": "e2e_single_01",
        "type": "single_topic",
        "expected_answerable": True,
        "query": "Summarize recent approaches for faithful adaptive iterative refinement in Retrieval-Augmented Generation (RAG).",
    },
    {
        "id": "e2e_single_02",
        "type": "single_topic",
        "expected_answerable": True,
        "query": "Summarize recent advances in multi-objective EEG channel selection for motor imagery brain-computer interfaces.",
    },
    # 2. Multi-paper comparison (2)
    {
        "id": "e2e_comp_01",
        "type": "multi_paper_compare",
        "expected_answerable": True,
        "query": "Compare dynamic computing, sparse cross-layer connections, and long-sequence modeling improvements for Mamba architectures.",
    },
    {
        "id": "e2e_comp_02",
        "type": "multi_paper_compare",
        "expected_answerable": True,
        "query": "Compare RAG vs GraphRAG and agentic RAG approaches for search and reasoning tasks.",
    },
    # 3. Conflicting findings (2)
    {
        "id": "e2e_conflict_01",
        "type": "conflicting_findings",
        "expected_answerable": True,
        "query": "Do genomic language models and state space models reliably learn positional regulatory logic across long-range DNA sequences?",
    },
    {
        "id": "e2e_conflict_02",
        "type": "conflicting_findings",
        "expected_answerable": True,
        "query": "Is GraphRAG or agentic RAG always worth its extra computational overhead compared to simpler vector RAG pipelines?",
    },
    # 4. Methodology and limitations (2)
    {
        "id": "e2e_method_01",
        "type": "methodology_limitations",
        "expected_answerable": True,
        "query": "What are the controllability, observability, stability, and computational limitations of structural state space models like Mamba?",
    },
    {
        "id": "e2e_method_02",
        "type": "methodology_limitations",
        "expected_answerable": True,
        "query": "What methodologies and limitations exist in artifact rejection and bad channel detection for motor imagery EEG-BCIs?",
    },
    # 5. Unanswerable questions (2)
    {
        "id": "e2e_unans_01",
        "type": "unanswerable",
        "expected_answerable": False,
        "query": "What are the clinical phase III survival rates of NanoCure-X for deep-sea hyperbaric decompression sickness?",
    },
    {
        "id": "e2e_unans_02",
        "type": "unanswerable",
        "expected_answerable": False,
        "query": "Compare superconducting bicycle frame aerodynamics tested during alpine Tour de France climbs.",
    },
]

ABSTENTION_COSINE_THRESHOLD = 0.38


def _is_valid_completed_artifact(artifact: dict[str, Any]) -> bool:
    """Return True only if an existing artifact represents a valid completed run."""
    if not artifact.get("id") or "expected_answerable" not in artifact:
        return False
    if artifact.get("abstained"):
        return True
    review = str(artifact.get("literature_review") or "")
    if not review or review.startswith("Error generating review:"):
        return False
    if not artifact.get("extracted_facts"):
        return False
    return True


def _row_from_artifact(artifact: dict[str, Any], skipped: bool = False) -> dict[str, Any]:
    vsum = artifact.get("verification_summary") or {}
    verified_claims = artifact.get("verified_claims") or []
    abstained = bool(artifact.get("abstained", False))
    expected_ans = bool(artifact.get("expected_answerable", True))

    if abstained:
        status = "completed"
    elif _is_valid_completed_artifact(artifact):
        status = "completed"
    else:
        status = "failed"

    sup = int(vsum.get("supported", 0))
    part = int(vsum.get("partially_supported", 0))
    contra = int(vsum.get("contradicted", 0))
    insuf = int(vsum.get("insufficient_evidence", 0))
    unver = int(vsum.get("unverified", sum(1 for c in verified_claims if c.get("verdict") == "unverified")))
    total_c = int(vsum.get("total_claims", len(verified_claims)))
    llm_ver = int(vsum.get("llm_verified_count", sum(1 for c in verified_claims if c.get("verification_method") == "llm")))

    return {
        "id": artifact["id"],
        "type": artifact.get("type", ""),
        "expected_answerable": expected_ans,
        "abstained": abstained,
        "status": status,
        "skipped_existing": skipped,
        "top_cosine": round(float(artifact.get("top_cosine_score", 0.0)), 3),
        "papers": len(artifact.get("retrieved_papers") or []),
        "facts": len(artifact.get("extracted_facts") or []),
        "claims_total": total_c,
        "llm_verified": llm_ver,
        "supported": sup,
        "partial": part,
        "contradicted": contra,
        "insufficient": insuf,
        "unverified": unver,
        "support_rate": vsum.get("claim_support_rate") if not abstained else None,
        "invalid_cite_rate": vsum.get("invalid_citation_rate") if not abstained else None,
        "tokens": int(artifact.get("total_tokens_used", 0)),
        "cost_usd": round(float(artifact.get("total_cost_usd", 0.0)), 5),
        "elapsed_sec": round(float(artifact.get("elapsed_sec", 0.0)), 2),
    }


def run_e2e_eval(
    artifacts_dir: Path = ARTIFACTS_DIR,
    skip_existing: bool = False,
    inter_query_delay: float = 0.0,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    deps = _get_deps()
    db = deps.db
    vs = deps.vector_store

    summary_rows: list[dict[str, Any]] = []
    skipped_count = 0
    executed_llm_queries = 0

    for idx, q in enumerate(E2E_QUESTIONS, start=1):
        qid = q["id"]
        query = q["query"]
        qtype = q["type"]
        expected_ans = q["expected_answerable"]
        art_path = artifacts_dir / f"{qid}.json"

        if skip_existing and art_path.exists():
            try:
                existing = json.loads(art_path.read_text(encoding="utf-8"))
                if _is_valid_completed_artifact(existing):
                    skipped_count += 1
                    row = _row_from_artifact(existing, skipped=True)
                    summary_rows.append(row)
                    print(f"[{idx}/{len(E2E_QUESTIONS)}] {qid} -> SKIPPED (valid completed artifact)")
                    continue
            except Exception as e:
                print(f"[{idx}/{len(E2E_QUESTIONS)}] {qid} -> Re-running invalid artifact ({e})")

        if executed_llm_queries > 0 and inter_query_delay > 0:
            time.sleep(inter_query_delay)

        print(f"\n[{idx}/{len(E2E_QUESTIONS)}] {qid} ({qtype}): {query[:80]}...", flush=True)
        t0 = time.perf_counter()

        vec_check = vs.vector_search(query, top_k=3)
        top_cosine = float(vec_check[0]["score"]) if vec_check else 0.0
        abstained = top_cosine < ABSTENTION_COSINE_THRESHOLD

        artifact: dict[str, Any] = {
            "id": qid,
            "type": qtype,
            "query": query,
            "expected_answerable": expected_ans,
            "top_cosine_score": round(top_cosine, 4),
            "abstention_threshold": ABSTENTION_COSINE_THRESHOLD,
            "abstained": abstained,
        }

        if abstained:
            elapsed = round(time.perf_counter() - t0, 2)
            artifact.update({
                "literature_review": "Insufficient evidence in the indexed corpus to answer this research question reliably.",
                "retrieved_papers": [],
                "retrieved_chunk_ids": [],
                "extracted_facts": [],
                "comparison_markdown": "",
                "verified_claims": [],
                "verification_summary": {},
                "elapsed_sec": elapsed,
            })
            art_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
            summary_rows.append(_row_from_artifact(artifact))
            print(f"  -> ABSTAINED (top_cosine={top_cosine:.3f}, expected_answerable={expected_ans})", flush=True)
            continue

        executed_llm_queries += 1
        raw_results = vs.hybrid_search(query, top_k=8, bm25_weight=0.7, vector_weight=0.3)
        chunks = [
            RetrievedChunk(
                chunk_id=r.get("chunk_id", ""),
                paper_id=r.get("paper_id", ""),
                text=r.get("text", ""),
                section=r.get("section", ""),
                page_number=r.get("page_number", 0),
                title=r.get("title", ""),
                authors=r.get("authors", []),
                published_year=r.get("published_year"),
                primary_category=r.get("primary_category", ""),
                pdf_url=r.get("pdf_url", ""),
                score=r.get("rrf_score", r.get("score", 0.0)),
            )
            for r in raw_results
        ]
        unique_pids = list(dict.fromkeys(c.paper_id for c in chunks if c.paper_id))

        state = ResearchState(
            research_query=query,
            session_id=f"e2e_{qid}",
            retrieved_chunks=chunks,
            papers_found=unique_pids,
        )

        ext_out = extractor_node(state)
        state = state.model_copy(update={
            "extracted_facts": ext_out.get("extracted_facts", []),
            "total_tokens_used": ext_out.get("total_tokens_used", state.total_tokens_used),
            "total_cost_usd": ext_out.get("total_cost_usd", state.total_cost_usd),
        })

        comps = build_paper_comparisons(state.extracted_facts, state.retrieved_chunks, db=db)
        comp_md = render_comparison_markdown(comps)

        syn_out = synthesizer_node(state)
        review = syn_out.get("literature_review", "")
        state = state.model_copy(update={
            "literature_review": review,
            "total_tokens_used": syn_out.get("total_tokens_used", state.total_tokens_used),
            "total_cost_usd": syn_out.get("total_cost_usd", state.total_cost_usd),
        })

        claims, vsum = verify_review_claims(
            review=review,
            retrieved_chunks=chunks,
            db=db,
            use_llm=True,
            max_claims=8,
            prefer_json_primary=True,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        artifact.update({
            "retrieved_papers": unique_pids,
            "retrieved_chunk_ids": [c.chunk_id for c in chunks],
            "extracted_facts": [f.model_dump() for f in state.extracted_facts],
            "paper_comparisons": [c.model_dump() for c in comps],
            "comparison_markdown": comp_md,
            "literature_review": review,
            "verified_claims": [c.model_dump(mode="json") for c in claims],
            "verification_summary": vsum.model_dump(mode="json"),
            "total_tokens_used": state.total_tokens_used,
            "total_cost_usd": state.total_cost_usd,
            "elapsed_sec": elapsed,
        })
        art_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

        row = _row_from_artifact(artifact)
        summary_rows.append(row)
        print(
            f"  -> {row['status'].upper()} in {elapsed}s | papers={row['papers']} facts={row['facts']} "
            f"claims={row['claims_total']} (S={row['supported']} P={row['partial']} "
            f"C={row['contradicted']} I={row['insufficient']} U={row['unverified']})",
            flush=True,
        )

    vs.close()

    completed_q = sum(1 for r in summary_rows if r["status"] == "completed")
    failed_q = sum(1 for r in summary_rows if r["status"] == "failed")
    ans_rows = [r for r in summary_rows if r["expected_answerable"] and r["status"] == "completed"]
    unans_rows = [r for r in summary_rows if not r["expected_answerable"]]
    total_claims = sum(r["claims_total"] for r in ans_rows)
    total_llm_ver = sum(r["llm_verified"] for r in ans_rows)
    total_sup = sum(r["supported"] for r in ans_rows)
    total_part = sum(r["partial"] for r in ans_rows)
    total_contra = sum(r["contradicted"] for r in ans_rows)
    total_insuf = sum(r["insufficient"] for r in ans_rows)
    total_unver = sum(r["unverified"] for r in ans_rows)
    denom = total_claims - total_unver

    agg = {
        "total_questions": len(summary_rows),
        "completed_queries": completed_q,
        "failed_queries": failed_q,
        "skipped_existing_queries": skipped_count,
        "evaluation_complete": (completed_q == len(summary_rows)),
        "unanswerable_abstained": sum(1 for r in unans_rows if r["abstained"]),
        "unanswerable_total": len(unans_rows),
        "total_claims": total_claims,
        "llm_verified_claims": total_llm_ver,
        "verification_coverage": round(total_llm_ver / total_claims, 4) if total_claims else 0.0,
        "supported": total_sup,
        "partially_supported": total_part,
        "contradicted": total_contra,
        "insufficient_evidence": total_insuf,
        "unverified": total_unver,
        "unverified_rate": round(total_unver / total_claims, 4) if total_claims else 0.0,
        "llm_supported_rate": round(total_sup / denom, 4) if denom > 0 else 0.0,
        "overall_weighted_support_rate": round((total_sup + 0.5 * total_part) / denom, 4) if denom > 0 else 0.0,
        "avg_invalid_cite_rate": round(
            sum(r["invalid_cite_rate"] or 0.0 for r in ans_rows) / len(ans_rows), 4
        ) if ans_rows else 0.0,
        "total_tokens": sum(r["tokens"] for r in summary_rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in summary_rows), 5),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in summary_rows) / len(summary_rows), 2),
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artifacts_dir": str(artifacts_dir),
        "abstention_threshold": ABSTENTION_COSINE_THRESHOLD,
        "aggregates": agg,
        "results": summary_rows,
    }
    with open(PROJECT_ROOT / "data" / "e2e_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# MARIS End-to-End 10-Question Research Report Evaluation",
        f"\n*Generated {report['timestamp']} | Artifacts dir: `{artifacts_dir}` | Complete: `{agg['evaluation_complete']}`*\n",
        "## Aggregate Summary\n",
        f"- **Queries:** `{agg['completed_queries']}/{agg['total_questions']}` completed, `{agg['failed_queries']}` failed, `{agg['skipped_existing_queries']}` skipped (valid existing)",
        f"- **Unanswerable Abstention:** `{agg['unanswerable_abstained']}/{agg['unanswerable_total']}` (cosine gate `{ABSTENTION_COSINE_THRESHOLD}`)",
        f"- **Claims:** `{agg['total_claims']}` total | **`{agg['llm_verified_claims']}` LLM-verified** (coverage: `{agg['verification_coverage']:.2%}`)",
        f"- **Verdicts (`S / P / C / I / U`):** `{agg['supported']} / {agg['partially_supported']} / {agg['contradicted']} / {agg['insufficient_evidence']} / {agg['unverified']}`",
        f"- **LLM-Supported Rate (among verified):** `{agg['llm_supported_rate']:.2%}` (weighted: `{agg['overall_weighted_support_rate']:.2%}`)",
        f"- **Unverified Rate:** `{agg['unverified_rate']:.2%}`",
        f"- **Avg Invalid Citation Rate:** `{agg['avg_invalid_cite_rate']:.2%}`",
        f"- **Total Tokens / Cost:** `{agg['total_tokens']}` tokens / `${agg['total_cost_usd']:.5f}`",
        f"- **Average Latency:** `{agg['avg_elapsed_sec']:.2f}s` per query\n",
        "## Per-Query Results\n",
        "| ID | Type | Status | Top Cos | Abstained | Papers | Facts | Claims (S/P/C/I/U) | Invalid Cite | Time |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        ic = "—" if r["invalid_cite_rate"] is None else f"{r['invalid_cite_rate']:.0%}"
        lines.append(
            f"| `{r['id']}` | `{r['type']}` | `{r['status']}` | {r['top_cosine']:.3f} | {'Yes' if r['abstained'] else 'No'} | "
            f"{r['papers']} | {r['facts']} | {r['claims_total']} ({r['supported']}/{r['partial']}/{r['contradicted']}/{r['insufficient']}/{r['unverified']}) | "
            f"{ic} | {r['elapsed_sec']:.1f}s |"
        )
    with open(PROJECT_ROOT / "data" / "e2e_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MARIS 10-question E2E report evaluation.")
    parser.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    parser.add_argument("--skip-existing", action="store_true", help="Skip only valid completed artifacts.")
    parser.add_argument("--inter-query-delay", type=float, default=0.0, help="Seconds to pause between LLM queries.")
    args = parser.parse_args()
    run_e2e_eval(
        artifacts_dir=Path(args.artifacts_dir),
        skip_existing=args.skip_existing,
        inter_query_delay=args.inter_query_delay,
    )
