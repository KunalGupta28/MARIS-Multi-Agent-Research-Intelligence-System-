"""
Evaluate MARIS Claim-Level Evidence Verifier against the hand-annotated benchmark.

Reports:
    - Overall verdict accuracy
    - Supported-claim precision & recall
    - Contradiction detection accuracy
    - Numeric-claim verification accuracy
    - Invalid-citation detection accuracy
    - Saves JSON & Markdown reports to `data/verifier_eval_report.{json,md}`
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.verifier import (
    ClaimDraft,
    VerdictLabel,
    heuristic_verdict,
    run_deterministic_checks,
    verify_review_claims,
)
from src.agents.state import RetrievedChunk
from src.storage.database import MARISDatabase

BENCH_PATH = PROJECT_ROOT / "data" / "benchmarks" / "claim_verification_benchmark.json"


def run_verifier_eval(use_llm: bool = False) -> dict:
    with open(BENCH_PATH, "r", encoding="utf-8") as f:
        bench = json.load(f)

    db = MARISDatabase()
    rows = []

    for case in bench["cases"]:
        chunks = [
            RetrievedChunk(chunk_id=p["chunk_id"], paper_id=p["paper_id"], text=p["text"])
            for p in case["passages"]
        ]
        chunk_lookup = {c.chunk_id: c.text for c in chunks}
        draft = ClaimDraft(
            claim_id=case["id"],
            claim_text=case["claim"],
            citation_indices=[1],
            paper_ids=case["paper_ids"],
            evidence_chunk_ids=[c.chunk_id for c in chunks],
        )

        if use_llm and chunks:
            fake_review = (
                f"{case['claim']}\n\n### References\n"
                f"[1]: Author, \"Title\", 2025. https://arxiv.org/abs/{case['paper_ids'][0]}"
            )
            results, _ = verify_review_claims(fake_review, chunks, db=db, use_llm=True, max_claims=1)
            pred_verdict = results[0].verdict.value
            det = results[0].deterministic_checks
            rationale = results[0].rationale
        else:
            det = run_deterministic_checks(draft, chunk_lookup, db=db)
            v = heuristic_verdict(det)
            pred_verdict = v.verdict.value
            rationale = v.rationale

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "expected": case["expected_verdict"],
            "predicted": pred_verdict,
            "verdict_match": pred_verdict == case["expected_verdict"],
            "expected_numeric_ok": case["expected_numeric_ok"],
            "predicted_numeric_ok": det.numeric_claims_matched,
            "numeric_match": det.numeric_claims_matched == case["expected_numeric_ok"],
            "expected_citation_valid": case["expected_citation_valid"],
            "predicted_citation_valid": det.citations_exist_in_db,
            "citation_match": det.citations_exist_in_db == case["expected_citation_valid"],
            "rationale": rationale,
        })

    n = len(rows) or 1
    sup_tp = sum(1 for r in rows if r["expected"] == "supported" and r["predicted"] == "supported")
    sup_fp = sum(1 for r in rows if r["expected"] != "supported" and r["predicted"] == "supported")
    sup_fn = sum(1 for r in rows if r["expected"] == "supported" and r["predicted"] != "supported")
    sup_prec = sup_tp / (sup_tp + sup_fp) if (sup_tp + sup_fp) else 0.0
    sup_rec = sup_tp / (sup_tp + sup_fn) if (sup_tp + sup_fn) else 0.0

    contra_cases = [r for r in rows if r["expected"] == "contradicted"]
    contra_acc = (
        sum(1 for r in contra_cases if r["predicted"] == "contradicted") / len(contra_cases)
        if contra_cases else 0.0
    )

    metrics = {
        "mode": "llm+deterministic" if use_llm else "deterministic_heuristic",
        "total_cases": len(rows),
        "overall_verdict_accuracy": round(sum(r["verdict_match"] for r in rows) / n, 4),
        "supported_precision": round(sup_prec, 4),
        "supported_recall": round(sup_rec, 4),
        "contradiction_detection_accuracy": round(contra_acc, 4),
        "numeric_verification_accuracy": round(sum(r["numeric_match"] for r in rows) / n, 4),
        "invalid_citation_detection_accuracy": round(sum(r["citation_match"] for r in rows) / n, 4),
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "cases": rows,
    }
    with open(PROJECT_ROOT / "data" / "verifier_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# MARIS Claim Verifier Evaluation Report",
        f"\n*Mode: `{metrics['mode']}` | Cases: {metrics['total_cases']} | {report['timestamp']}*\n",
        f"- **Overall Verdict Accuracy:** `{metrics['overall_verdict_accuracy']:.2%}`",
        f"- **Supported Precision / Recall:** `{metrics['supported_precision']:.2%}` / `{metrics['supported_recall']:.2%}`",
        f"- **Contradiction Detection Accuracy:** `{metrics['contradiction_detection_accuracy']:.2%}`",
        f"- **Numeric Verification Accuracy:** `{metrics['numeric_verification_accuracy']:.2%}`",
        f"- **Invalid Citation Detection Accuracy:** `{metrics['invalid_citation_detection_accuracy']:.2%}`\n",
        "| ID | Category | Expected | Predicted | Match | Num OK | Cite Valid |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        md.append(
            f"| `{r['id']}` | {r['category']} | `{r['expected']}` | `{r['predicted']}` | "
            f"{'✅' if r['verdict_match'] else '❌'} | {'✅' if r['numeric_match'] else '❌'} | {'✅' if r['citation_match'] else '❌'} |"
        )
    with open(PROJECT_ROOT / "data" / "verifier_eval_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n".join(md))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MARIS claim-level verifier.")
    parser.add_argument("--use-llm", action="store_true", help="Run live LLM verification alongside deterministic checks.")
    args = parser.parse_args()
    run_verifier_eval(use_llm=args.use_llm)
