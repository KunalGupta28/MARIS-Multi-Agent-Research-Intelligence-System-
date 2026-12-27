"""Read-only claim-level error analysis for an E2E artifact JSON file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def analyze(artifact_path: Path, out_path: Path) -> None:
    d = json.loads(artifact_path.read_text(encoding="utf-8"))
    lines = [
        f"# Error Analysis — `{artifact_path.name}` (Baseline, Preserved)",
        "",
        f"- **Query:** {d['query']}",
        f"- **Retrieved Papers:** `{d['retrieved_papers']}`",
        f"- **Retrieved Chunks:** `{len(d['retrieved_chunk_ids'])}`",
        f"- **Extracted Facts:** `{len(d['extracted_facts'])}`",
        f"- **Tokens / Cost / Latency:** `{d['total_tokens_used']}` / `${d['total_cost_usd']:.5f}` / `{d['elapsed_sec']}s`",
        f"- **Invalid Citation Rate:** `{d['verification_summary'].get('invalid_citation_rate', 0.0):.0%}`",
        "",
        "| Claim ID | Paper(s) | Linked Chunks | Overlap | Verdict | Actual Method | Root-Cause Stage | Rationale |",
        "| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    counts: dict[str, int] = {}
    for c in d["verified_claims"]:
        rat = c.get("rationale", "")
        is_fallback = rat.startswith("High lexical overlap") or rat.startswith("Moderate lexical overlap")
        method = "heuristic_fallback" if is_fallback else "llm"
        if is_fallback:
            stage = "verifier_fallback (MALFORMED_OUTPUT + OpenAI 429)"
        elif c["verdict"] == "insufficient_evidence":
            stage = "chunk_linking_or_synthesis"
        elif c["verdict"] == "partially_supported":
            stage = "synthesis_overclaim"
        else:
            stage = "none"
        counts[stage] = counts.get(stage, 0) + 1
        clean_rat = rat.replace("|", "/").replace("\n", " ")[:120]
        lines.append(
            f"| `{c['claim_id']}` | `{', '.join(c['paper_ids'])}` | "
            f"`{', '.join(x[:6] for x in c['evidence_chunk_ids'])}` | "
            f"{c['deterministic_checks']['lexical_overlap']:.0%} | `{c['verdict']}` | "
            f"`{method}` | `{stage}` | {clean_rat} |"
        )

    lines.extend(["", "## Root-Cause Breakdown", ""])
    for stage, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        lines.append(f"- **`{stage}`**: `{cnt}/{len(d['verified_claims'])}` claims")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01.json"
    dst = PROJECT_ROOT / "data" / f"{src.stem}_error_analysis.md"
    analyze(src, dst)
