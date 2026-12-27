"""
Controlled v4 vs v5 Synthesizer A/B check on `e2e_single_01`.

Reuses the EXACT same retrieved papers, chunks, and extracted facts from
`data/e2e_artifacts/e2e_single_01.json` — ONLY `SYNTHESIZER_PROMPT` changes!
Saves to `data/e2e_artifacts_v5/e2e_single_01.json` and reports:
    - review length & completeness
    - verification coverage, supported / partial / contradicted / insufficient / unverified
    - explicit scan for the 2 baseline overclaim phrases ("builds on" / "ethical safeguards" / "neutrality")
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.nodes import synthesizer_node
from src.agents.state import ExtractedFact, ResearchState, RetrievedChunk
from src.agents.verifier import verify_review_claims
from src.storage.database import MARISDatabase

BASELINE = PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01.json"
OUT_DIR = PROJECT_ROOT / "data" / "e2e_artifacts_v5"
OUT_PATH = OUT_DIR / "e2e_single_01.json"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    db = MARISDatabase()

    chunk_map = db.get_chunks_batch(base["retrieved_chunk_ids"])
    chunks = [
        RetrievedChunk(
            chunk_id=cid,
            paper_id=chunk_map[cid]["paper_id"],
            text=chunk_map[cid]["text"],
            section=chunk_map[cid].get("section", ""),
            page_number=chunk_map[cid].get("page_number", 0),
        )
        for cid in base["retrieved_chunk_ids"]
        if cid in chunk_map
    ]
    facts = [ExtractedFact(**f) for f in base["extracted_facts"]]

    state = ResearchState(
        research_query=base["query"],
        session_id="e2e_single_01_v5",
        retrieved_chunks=chunks,
        papers_found=base["retrieved_papers"],
        extracted_facts=facts,
    )

    t0 = time.perf_counter()
    syn_out = synthesizer_node(state)
    review = syn_out.get("literature_review", "")
    syn_elapsed = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    claims, vsum = verify_review_claims(
        review=review,
        retrieved_chunks=chunks,
        db=db,
        use_llm=True,
        max_claims=8,
        prefer_json_primary=True,
    )
    ver_elapsed = round(time.perf_counter() - t1, 2)

    review_low = review.lower()
    flagged_terms = {
        "builds_on_fair_rag": bool(re.search(r"farsiqa.{0,60}(builds on|adapts|extends).{0,40}fair-?rag", review_low)),
        "builds_on_any": bool(re.search(r"\b(builds on|building on|derives from|extends the)\b", review_low)),
        "ethical_safeguards": "ethical safeguard" in review_low,
        "neutrality": "neutrality" in review_low,
        "guarantees_hallucination_free": "hallucination-free" in review_low or "guarantees hallucination" in review_low,
    }

    artifact = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "based_on": "e2e_single_01.json",
        "experiment": "v5_tightened_synthesizer_prompt",
        "query": base["query"],
        "retrieved_papers": base["retrieved_papers"],
        "retrieved_chunk_ids": base["retrieved_chunk_ids"],
        "extracted_facts": base["extracted_facts"],
        "literature_review": review,
        "review_chars": len(review),
        "synthesis_elapsed_sec": syn_elapsed,
        "verification_elapsed_sec": ver_elapsed,
        "flagged_overclaim_terms": flagged_terms,
        "verified_claims": [c.model_dump(mode="json") for c in claims],
        "verification_summary": vsum.model_dump(mode="json"),
    }
    OUT_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    print("=== CONTROLLED v5 SYNTHESIS + VERIFICATION CHECK ===")
    print(f"Review chars:           {len(review)} (v1 baseline was {len(base['literature_review'])})")
    print(f"Synthesis / Verify:     {syn_elapsed:.2f}s / {ver_elapsed:.2f}s")
    print(f"Total claims:           {vsum.total_claims}")
    print(f"LLM-verified coverage:  {vsum.verification_coverage:.2%} ({vsum.llm_verified_count}/{vsum.total_claims})")
    print(f"Unverified:             {vsum.unverified} ({vsum.unverified_rate:.2%})")
    print(f"Verdicts (S/P/C/I/U):   {vsum.supported}/{vsum.partially_supported}/{vsum.contradicted}/{vsum.insufficient_evidence}/{vsum.unverified}")
    print(f"LLM-supported rate:     {(vsum.supported / vsum.llm_verified_count):.2%}" if vsum.llm_verified_count else "N/A")
    print(f"Invalid citation rate:  {vsum.invalid_citation_rate:.2%}")
    print(f"Flagged overclaims:     {flagged_terms}")


if __name__ == "__main__":
    main()
