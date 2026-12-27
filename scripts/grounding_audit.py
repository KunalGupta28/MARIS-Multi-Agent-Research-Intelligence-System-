"""
Deep evidence-grounding audit comparing `e2e_single_01_v3.json` and `e2e_single_01_v4.json`
against the exact source passages in `data/maris.db` and extracted facts in `e2e_single_01.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.storage.database import MARISDatabase


def main() -> None:
    base = json.loads((PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01.json").read_text(encoding="utf-8"))
    v3 = json.loads((PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01_v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((PROJECT_ROOT / "data" / "e2e_artifacts" / "e2e_single_01_v4.json").read_text(encoding="utf-8"))

    v3_map = {c["claim_id"]: c for c in v3["verified_claims"]}
    db = MARISDatabase()
    all_chunk_ids = list({cid for c in v4["verified_claims"] for cid in c["evidence_chunk_ids"]})
    chunks = db.get_chunks_batch(all_chunk_ids)

    lines = [
        "# Evidence-Grounding Audit — `e2e_single_01` (`v3` vs `v4`)",
        "",
        f"- **Query:** {v4['query']}",
        f"- **Retrieved Papers:** `{v4['retrieved_papers']}`",
        "",
    ]

    for c in v4["verified_claims"]:
        cid = c["claim_id"]
        c3 = v3_map.get(cid, {})
        diff_flag = " *(DIFF v3→v4)*" if c3.get("verdict") != c["verdict"] else ""
        lines.extend([
            f"## `{cid}` — `{c['verdict']}`{diff_flag}",
            f"- **v3 verdict:** `{c3.get('verdict')}` | **v4 verdict:** `{c['verdict']}`",
            f"- **Claim:** {c['claim_text']}",
            f"- **Papers cited:** `{c['paper_ids']}` | **Linked chunks:** `{c['evidence_chunk_ids']}`",
            f"- **v4 rationale:** {c['rationale']}",
            f"- **v3 rationale:** {c3.get('rationale', '')}",
            "- **Linked passage snippets:**",
        ])
        for ch_id in c["evidence_chunk_ids"]:
            ch = chunks.get(ch_id)
            if ch:
                snip = ch["text"].replace("\n", " ")[:220]
                lines.append(f"  - `{ch_id}` ({ch['paper_id']}, {ch.get('section', '')}): \"{snip}...\"")
        lines.append("")

    out_path = PROJECT_ROOT / "data" / "e2e_single_01_grounding_audit.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(v4['verified_claims'])} claims audited).")

    # Print concise diff summary for the 2 changed claims
    print("\n=== v3 vs v4 VERDICT DIFFS ===")
    for c in v4["verified_claims"]:
        c3 = v3_map.get(c["claim_id"], {})
        if c3.get("verdict") != c["verdict"]:
            print(f"\n[{c['claim_id']}] {c3.get('verdict')} -> {c['verdict']}")
            print(f"  Claim: {c['claim_text']}")
            print(f"  v3: {c3.get('rationale', '')[:200]}")
            print(f"  v4: {c['rationale'][:200]}")


if __name__ == "__main__":
    main()
