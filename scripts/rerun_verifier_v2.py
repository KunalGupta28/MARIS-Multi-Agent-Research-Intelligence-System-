"""
Controlled A/B rerun of the upgraded single-claim verifier on the EXACT SAME
review and retrieved chunks from `data/e2e_artifacts/e2e_single_01.json`.

Saves the result separately to `data/e2e_artifacts/e2e_single_01_v2.json`
without modifying the original baseline artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.state import RetrievedChunk
from src.agents.verifier import verify_review_claims
from src.storage.database import MARISDatabase

BASELINE_PATH = PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01.json"
V2_PATH = PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01_v2.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled verifier A/B rerun on baseline claims.")
    parser.add_argument("--out", type=str, default=str(V2_PATH))
    parser.add_argument("--json-primary", action="store_true", help="Use strict JSON prompt as primary call.")
    args = parser.parse_args()
    out_path = Path(args.out)

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    db = MARISDatabase()

    # Rebuild the EXACT same retrieved chunks from SQLite so zero retrieval/generation variance
    chunk_map = db.get_chunks_batch(baseline["retrieved_chunk_ids"])
    chunks = [
        RetrievedChunk(
            chunk_id=cid,
            paper_id=chunk_map[cid]["paper_id"],
            text=chunk_map[cid]["text"],
            section=chunk_map[cid].get("section", ""),
            page_number=chunk_map[cid].get("page_number", 0),
        )
        for cid in baseline["retrieved_chunk_ids"]
        if cid in chunk_map
    ]

    t0 = time.perf_counter()
    results, summary = verify_review_claims(
        review=baseline["literature_review"],
        retrieved_chunks=chunks,
        db=db,
        use_llm=True,
        max_claims=len(baseline["verified_claims"]),
        prefer_json_primary=args.json_primary,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    retries_attempted = sum(1 for r in results if r.retry_attempted)
    retries_recovered = sum(1 for r in results if r.retry_attempted and r.verification_method == "llm")

    v2_artifact = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline_artifact": BASELINE_PATH.name,
        "query": baseline["query"],
        "retrieved_papers": baseline["retrieved_papers"],
        "retrieved_chunk_ids": baseline["retrieved_chunk_ids"],
        "verification_elapsed_sec": elapsed,
        "retries_attempted": retries_attempted,
        "retries_recovered": retries_recovered,
        "verified_claims": [r.model_dump(mode="json") for r in results],
        "verification_summary": summary.model_dump(mode="json"),
    }
    out_path.write_text(json.dumps(v2_artifact, indent=2), encoding="utf-8")

    s = summary
    llm_sup = s.supported / s.llm_verified_count if s.llm_verified_count else 0.0
    print("=== CONTROLLED VERIFIER A/B COMPARISON (e2e_single_01) ===")
    print(f"Elapsed (verification only): {elapsed:.2f}s")
    print(f"Total claims:                {s.total_claims}")
    print(f"LLM-verified claims:         {s.llm_verified_count}")
    print(f"Verification coverage:       {s.verification_coverage:.2%}")
    print(f"Unverified claims:           {s.unverified} ({s.unverified_rate:.2%})")
    print(f"Retries attempted/recovered: {retries_attempted}/{retries_recovered}")
    print(f"Verdicts: supported={s.supported}, partial={s.partially_supported}, contradicted={s.contradicted}, insufficient={s.insufficient_evidence}, unverified={s.unverified}")
    print(f"LLM-supported rate:          {llm_sup:.2%}")
    print("\nPer-claim:")
    for r in results:
        print(
            f"  {r.claim_id} | {r.verdict.value:22s} | method={r.verification_method:9s} "
            f"| retry={r.retry_attempted} | err={r.error_category} | {r.rationale[:90]}"
        )


if __name__ == "__main__":
    main()
