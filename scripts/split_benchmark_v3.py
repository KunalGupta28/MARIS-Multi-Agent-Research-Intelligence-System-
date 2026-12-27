"""
Split `maris_benchmark_v3.json` into a stratified 65-query dev set and
20-query held-out test set (preserving category proportions).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V3_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v3.json"
DEV_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v3_dev.json"
TEST_PATH = PROJECT_ROOT / "data" / "benchmarks" / "maris_benchmark_v3_test.json"


def main(seed: int = 42) -> None:
    rng = random.Random(seed)
    with open(V3_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    answerable = [
        q for q in data["questions"] if q.get("expected_answerable") and q.get("ground_truth_papers")
    ]
    by_cat: dict[str, list[dict]] = {}
    for q in answerable:
        by_cat.setdefault(q.get("category_type", "general"), []).append(q)

    # Fixed stratified test counts totaling 20 queries
    test_counts = {
        "title_based": 6,
        "paraphrased": 6,
        "multi_paper_compare": 4,
        "trade_off_conflict": 4,
    }

    dev_qs: list[dict] = []
    test_qs: list[dict] = []
    for cat, group in sorted(by_cat.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        n_test = min(test_counts.get(cat, max(1, len(group) // 4)), len(shuffled))
        test_qs.extend(shuffled[:n_test])
        dev_qs.extend(shuffled[n_test:])

    for out_path, name, subset in [
        (DEV_PATH, "MARIS v3 Stratified Dev Set", dev_qs),
        (TEST_PATH, "MARIS v3 Stratified Held-Out Test Set", test_qs),
    ]:
        counts: dict[str, int] = {}
        for q in subset:
            c = q.get("category_type", "general")
            counts[c] = counts.get(c, 0) + 1
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "name": name,
                    "seed": seed,
                    "based_on": "maris_benchmark_v3.json",
                    "question_count": len(subset),
                    "category_counts": counts,
                    "questions": subset,
                },
                f,
                indent=2,
            )
        print(f"Wrote {out_path.name}: {len(subset)} queries {counts}")


if __name__ == "__main__":
    main()
