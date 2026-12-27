"""
Tests for MARIS v0.2 upgrades:
    - Claim-level evidence verification (Priority 1)
    - Serious eval metrics (Priority 2)
    - Metadata filtering & reranker graceful fallback (Priority 3)
    - Resilience: error classification, circuit breaker, cost, checkpointer, error_handler (Priority 4)
    - Background job persistence (Priority 5)
    - Research comparison engine (Priority 6)
"""

import pytest

from src.agents.comparison import (
    build_paper_comparisons,
    comparison_node,
    render_comparison_markdown,
)
from src.agents.graph import build_research_graph, compile_graph, error_handler_node
from src.agents.llm import (
    CircuitBreaker,
    ErrorCategory,
    classify_error,
    estimate_cost_usd,
    invoke_with_resilience,
)
from src.agents.state import ExtractedFact, ResearchState, RetrievedChunk
from src.agents.verifier import (
    VerdictLabel,
    extract_atomic_claims,
    heuristic_verdict,
    parse_reference_map,
    run_deterministic_checks,
    verify_review_claims,
)
from src.eval.metrics import (
    calculate_abstention_accuracy,
    calculate_citation_precision,
    calculate_citation_recall,
    calculate_invalid_citation_rate,
    calculate_percentile,
)
from src.storage.reranker import CrossEncoderReranker


class TestClaimVerification:
    def _sample_review(self):
        return (
            "## Literature Review\n\n"
            "Mamba state space models achieve linear-time sequence modeling with 84.2% accuracy on LRA [1]. "
            "Transformers scale quadratically with sequence length [2].\n\n"
            "### References\n"
            '[1]: Gu et al., "Mamba", 2023. https://arxiv.org/abs/2312.00752\n'
            '[2]: Vaswani et al., "Attention Is All You Need", 2017. https://arxiv.org/abs/1706.03762'
        )

    def test_parse_reference_map(self):
        ref_map = parse_reference_map(self._sample_review())
        assert ref_map[1] == "2312.00752"
        assert ref_map[2] == "1706.03762"

    def test_verify_review_claims_offline_and_persist(self, db):
        db.upsert_paper("2312.00752", "Mamba", ["Gu"], published_date="2023-12-01")
        db.upsert_paper("1706.03762", "Attention Is All You Need", ["Vaswani"], published_date="2017-06-12")
        db.create_session("sess_v1", "SSM vs Transformer")

        chunks = [
            RetrievedChunk(
                chunk_id="ch_mamba",
                paper_id="2312.00752",
                text="Mamba state space models achieve linear-time sequence modeling with 84.2% accuracy on LRA benchmark.",
            ),
            RetrievedChunk(
                chunk_id="ch_trans",
                paper_id="1706.03762",
                text="Standard transformer self-attention scales quadratically with input sequence length.",
            ),
        ]
        results, summary = verify_review_claims(self._sample_review(), chunks, db=db, use_llm=False)

        assert summary.total_claims == 2
        assert summary.invalid_citation_rate == 0.0
        assert results[0].verdict == VerdictLabel.SUPPORTED
        assert results[0].deterministic_checks.numeric_claims_matched is True

        db.save_claim_verifications("sess_v1", [r.model_dump(mode="json") for r in results])
        loaded = db.get_claim_verifications("sess_v1")
        assert len(loaded) == 2

    def test_unmatched_number_flagged_partial(self, db):
        db.upsert_paper("2312.00752", "Mamba", ["Gu"])
        review = (
            "## Review\n\n"
            "Mamba improves accuracy by 99.9% on every benchmark [1].\n\n"
            "### References\n"
            '[1]: Gu et al., "Mamba", 2023. https://arxiv.org/abs/2312.00752'
        )
        chunks = [RetrievedChunk(chunk_id="c1", paper_id="2312.00752", text="Mamba is a selective state space model.")]
        claims = extract_atomic_claims(review, chunks)
        det = run_deterministic_checks(claims[0], {"c1": chunks[0].text}, db=db)
        assert det.numeric_claims_matched is False
        assert "99.9%" in det.unmatched_numbers
        verdict = heuristic_verdict(det)
        assert verdict.verdict == VerdictLabel.PARTIALLY_SUPPORTED


class TestReliability:
    def test_classify_error(self):
        assert classify_error(RuntimeError("HTTP 429 rate limit exceeded")) == ErrorCategory.RATE_LIMIT
        assert classify_error(TimeoutError("request timeout")) == ErrorCategory.TRANSIENT
        assert classify_error(ValueError("JSON validation failed")) == ErrorCategory.MALFORMED_OUTPUT
        assert classify_error(RuntimeError("401 invalid api key")) == ErrorCategory.PERMANENT

    def test_circuit_breaker_opens_and_resets(self):
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=60.0)
        assert cb.allow_request("groq") is True
        cb.record_failure("groq")
        assert cb.status("groq") == "closed"
        cb.record_failure("groq")
        assert cb.status("groq") == "open"
        assert cb.allow_request("groq") is False
        cb.record_success("groq")
        assert cb.status("groq") == "closed"

    def test_malformed_output_does_not_trip_circuit_breaker(self):
        from src.agents.llm import get_circuit_breaker

        class BadJsonChain:
            def invoke(self, x):
                raise ValueError("JSON validation failed: invalid schema")

        provider_key = "test_malformed_no_trip"
        cb = get_circuit_breaker()
        for _ in range(4):
            with pytest.raises(ValueError):
                invoke_with_resilience(BadJsonChain(), {}, max_attempts=1, base_delay=0.0, provider=provider_key)
        assert cb.status(provider_key) == "closed"

    def test_estimate_cost(self):
        cost = estimate_cost_usd("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000)
        assert abs(cost - 0.75) < 1e-6

    def test_invoke_with_resilience_failover(self):
        class FailingChain:
            def invoke(self, x):
                raise RuntimeError("HTTP 429 Too Many Requests")

        class GoodResp:
            content = "recovered"
            usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}

        class GoodChain:
            def invoke(self, x):
                return GoodResp()

        res = invoke_with_resilience(
            FailingChain(),
            {"q": "test"},
            fallback_chain_factory=lambda: GoodChain(),
            max_attempts=1,
            base_delay=0.0,
            provider="test_primary_failover",
        )
        assert res.used_fallback is True
        assert res.response.content == "recovered"
        assert res.total_tokens == 15

    def test_graph_includes_new_nodes_and_checkpointer(self):
        graph = build_research_graph()
        for node in ("planner", "retriever", "extractor", "comparator", "synthesizer", "verifier", "error_handler"):
            assert node in graph.nodes
        compiled = compile_graph(with_checkpointer=True)
        assert compiled is not None

    def test_error_handler_node(self):
        state = ResearchState(failed_node="synthesizer", errors=["boom"])
        out = error_handler_node(state)
        assert out["current_step"] == "complete"
        assert out["agent_trace"][0].status == "recovered"


class TestComparisonEngine:
    def test_build_and_render_comparisons(self, db):
        db.upsert_paper("2312.00752", "Mamba", ["Gu"], published_date="2023-12-01")
        db.upsert_paper("1706.03762", "Attention Is All You Need", ["Vaswani"], published_date="2017-06-12")
        facts = [
            ExtractedFact(
                paper_id="2312.00752",
                title="Mamba",
                methods=["Selective SSM"],
                datasets=["LRA"],
                key_results=["Linear scaling"],
                limitations=["Hardware-specific kernel"],
            ),
            ExtractedFact(
                paper_id="1706.03762",
                title="Attention Is All You Need",
                methods=["Transformer"],
                datasets=["WMT14"],
                key_results=["28.4 BLEU"],
                limitations=["Quadratic attention"],
            ),
        ]
        chunks = [RetrievedChunk(chunk_id="c_m", paper_id="2312.00752", text="Mamba")]
        comps = build_paper_comparisons(facts, chunks, db=db)
        assert [c.published_year for c in comps] == [2017, 2023]
        md = render_comparison_markdown(comps)
        assert "Research Comparison Matrix" in md
        assert "Chronological Research Timeline" in md

    def test_comparison_node_empty_facts(self):
        out = comparison_node(ResearchState(extracted_facts=[]))
        assert out["paper_comparisons"] == []


class TestAdvancedMetricsAndStorage:
    def test_new_metrics(self):
        assert calculate_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
        assert calculate_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)
        assert calculate_citation_precision({"a", "b"}, {"a", "c"}) == 0.5
        assert calculate_citation_recall({"a", "b"}, {"a", "c"}) == 0.5
        assert calculate_invalid_citation_rate({"a", "fake"}, {"a", "b"}) == 0.5
        assert calculate_abstention_accuracy(
            [
                {"expected_answerable": True, "abstained": False},
                {"expected_answerable": False, "abstained": True},
                {"expected_answerable": False, "abstained": False},
            ]
        ) == pytest.approx(2 / 3)

    def test_metadata_matches_and_reranker_fallback(self, vs):
        item = {"section": "Methods", "published_year": 2024, "primary_category": "cs.CL", "authors": ["Alice Smith"]}
        assert vs._metadata_matches(item, {"year_min": 2023, "category": "cs.CL", "author": "alice"}) is True
        assert vs._metadata_matches(item, {"year_min": 2025}) is False
        assert vs._metadata_matches(item, {"section": "Results"}) is False

        rr = CrossEncoderReranker()
        rr._unavailable = True
        cands = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
        assert len(rr.rerank("q", cands, top_k=1)) == 1

    def test_job_persistence(self, db):
        db.create_job("job_1", "RAG comparison", {"use_reranker": False})
        db.update_job("job_1", status="running", current_node="Retriever", progress=0.4, message="Searching...")
        job = db.get_job("job_1")
        assert job["status"] == "running"
        assert job["progress"] == 0.4
        assert len(db.list_jobs()) == 1

    def test_eval_v4_helpers(self):
        from src.eval.eval_v4 import bootstrap_ci, graded_ndcg_at_k, infer_query_time_filter

        assert infer_query_time_filter("Do genomic models learn regulatory logic?") == {"category": "q-bio.GN"}
        assert infer_query_time_filter("EEG electrode selection for motor imagery") == {"category": "cs.HC"}
        assert infer_query_time_filter("Compare Mamba and Transformers") is None

        rel = {"p1": 3, "p2": 1}
        assert graded_ndcg_at_k(["p1", "p2"], rel, k=5) == pytest.approx(1.0)
        assert graded_ndcg_at_k(["p2", "p1"], rel, k=5) < 1.0

        lo, hi = bootstrap_ci([0.8, 0.9, 1.0, 0.7], n_boot=200, seed=42)
        assert 0.7 <= lo <= hi <= 1.0

    def test_reranker_ablation_dedup_and_paired_ci(self):
        from src.eval.reranker_ablation import _dedup_chunks_by_paper, paired_bootstrap_ci

        ranked = [
            {"paper_id": "A", "chunk_id": "a1"},
            {"paper_id": "A", "chunk_id": "a2"},
            {"paper_id": "B", "chunk_id": "b1"},
            {"paper_id": "C", "chunk_id": "c1"},
        ]
        deduped = _dedup_chunks_by_paper(ranked)
        assert [c["paper_id"] for c in deduped] == ["A", "B", "C"]
        assert [c["chunk_id"] for c in deduped] == ["a1", "b1", "c1"]

        ci = paired_bootstrap_ci([0.8, 0.9, 0.85], [0.8, 0.91, 0.85], n_boot=200, seed=42)
        assert ci["excludes_zero"] is False
        assert ci["ci_95"][0] <= ci["mean_diff"] <= ci["ci_95"][1]

    def test_verifier_marks_llm_failure_as_unverified(self, db, monkeypatch):
        from src.agents import verifier as ver_mod
        from src.agents.verifier import VerdictLabel, verify_review_claims

        db.upsert_paper("2312.00752", "Mamba", ["Gu"])
        review = (
            "## Review\n\n"
            "Mamba introduces selective state space models for long sequences [1].\n\n"
            "### References\n"
            '[1]: Gu et al., "Mamba", 2023. https://arxiv.org/abs/2312.00752'
        )
        chunks = [RetrievedChunk(chunk_id="c1", paper_id="2312.00752", text="Mamba introduces selective state space models.")]

        def _boom(*a, **kw):
            raise ValueError("JSON validation failed")

        monkeypatch.setattr(ver_mod, "invoke_with_resilience", _boom)
        monkeypatch.setattr(ver_mod, "get_llm", lambda *a, **kw: type("M", (), {"with_structured_output": lambda s, x: x})())
        results, summary = verify_review_claims(review, chunks, db=db, use_llm=True)
        assert results[0].verdict == VerdictLabel.UNVERIFIED
        assert results[0].verification_method == "none"
        assert results[0].error_category == "malformed"
        assert results[0].heuristic_diagnostic is not None
        assert summary.unverified == 1
        assert summary.llm_verified_count == 0
        assert summary.verification_coverage == 0.0
        assert summary.unverified_rate == 1.0
        assert results[0].retry_attempted is True
        assert results[0].original_error is not None
        assert results[0].retry_error is not None

    def test_verifier_strict_json_recovery_succeeds(self, db, monkeypatch):
        from src.agents import verifier as ver_mod
        from src.agents.llm import ResilienceResult
        from src.agents.verifier import VerdictLabel, verify_review_claims

        db.upsert_paper("2312.00752", "Mamba", ["Gu"])
        review = (
            "## Review\n\n"
            "Mamba introduces selective state space models for long sequences [1].\n\n"
            "### References\n"
            '[1]: Gu et al., "Mamba", 2023. https://arxiv.org/abs/2312.00752'
        )
        chunks = [RetrievedChunk(chunk_id="c1", paper_id="2312.00752", text="Mamba introduces selective state space models.")]

        calls = {"n": 0}

        def _fake_resilience(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("JSON validation failed on structured output")
            fake_resp = type("R", (), {
                "content": '{"verdict":"supported","confidence":0.9,"rationale":"Directly stated.","corrected_claim":""}'
            })()
            return ResilienceResult(
                response=fake_resp,
                provider_used="groq",
                model_used="openai/gpt-oss-120b",
                attempts=1,
                used_fallback=False,
            )

        from langchain_core.runnables import RunnableLambda

        class _DummyLLM:
            def with_structured_output(self, schema):
                return RunnableLambda(lambda x: x)

            def __call__(self, x):
                return x

        monkeypatch.setattr(ver_mod, "invoke_with_resilience", _fake_resilience)
        monkeypatch.setattr(ver_mod, "get_llm", lambda *a, **kw: _DummyLLM())
        results, summary = verify_review_claims(review, chunks, db=db, use_llm=True)
        assert results[0].verdict == VerdictLabel.SUPPORTED
        assert results[0].verification_method == "llm"
        assert results[0].retry_attempted is True
        assert results[0].provider == "groq"
        assert summary.verification_coverage == 1.0
        assert summary.unverified_rate == 0.0

    def test_verifier_rate_limit_skips_json_retry(self, db, monkeypatch):
        from src.agents import verifier as ver_mod
        from src.agents.verifier import VerdictLabel, verify_review_claims
        from langchain_core.runnables import RunnableLambda

        db.upsert_paper("2312.00752", "Mamba", ["Gu"])
        review = "## Review\n\nMamba scales linearly [1].\n\n### References\n[1]: Gu, \"Mamba\", 2023. https://arxiv.org/abs/2312.00752"
        chunks = [RetrievedChunk(chunk_id="c1", paper_id="2312.00752", text="Mamba scales linearly.")]

        class _DummyLLM:
            def with_structured_output(self, schema):
                return RunnableLambda(lambda x: x)
            def __call__(self, x):
                return x

        def _rate_limited(*a, **kw):
            raise RuntimeError("HTTP 429 rate limit exceeded")

        monkeypatch.setattr(ver_mod, "invoke_with_resilience", _rate_limited)
        monkeypatch.setattr(ver_mod, "get_llm", lambda *a, **kw: _DummyLLM())
        monkeypatch.setattr(ver_mod, "get_fallback_llm", lambda *a, **kw: _DummyLLM())
        results, summary = verify_review_claims(review, chunks, db=db, use_llm=True)
        assert results[0].verdict == VerdictLabel.UNVERIFIED
        assert results[0].retry_attempted is False
        assert results[0].error_category == "rate_limit"
        assert results[0].fallback_error is not None
        assert summary.unverified == 1

    def test_verifier_auth_error_no_retry_no_fallback(self, db, monkeypatch):
        from src.agents import verifier as ver_mod
        from src.agents.verifier import VerdictLabel, verify_review_claims
        from langchain_core.runnables import RunnableLambda

        db.upsert_paper("2312.00752", "Mamba", ["Gu"])
        review = "## Review\n\nMamba scales linearly [1].\n\n### References\n[1]: Gu, \"Mamba\", 2023. https://arxiv.org/abs/2312.00752"
        chunks = [RetrievedChunk(chunk_id="c1", paper_id="2312.00752", text="Mamba scales linearly.")]

        class _DummyLLM:
            def with_structured_output(self, schema):
                return RunnableLambda(lambda x: x)
            def __call__(self, x):
                return x

        calls = {"n": 0}
        def _auth_fail(*a, **kw):
            calls["n"] += 1
            raise RuntimeError("401 invalid api key")

        monkeypatch.setattr(ver_mod, "invoke_with_resilience", _auth_fail)
        monkeypatch.setattr(ver_mod, "get_llm", lambda *a, **kw: _DummyLLM())
        results, _ = verify_review_claims(review, chunks, db=db, use_llm=True)
        assert results[0].verdict == VerdictLabel.UNVERIFIED
        assert results[0].retry_attempted is False
        assert results[0].fallback_error is None
        assert calls["n"] == 1

    def test_synthesizer_prompt_enforces_grounding_boundaries(self):
        from src.agents.nodes import SYNTHESIZER_PROMPT

        sys_text = str(SYNTHESIZER_PROMPT.messages[0].prompt.template).lower()
        assert "no invented relationships between papers" in sys_text
        assert "builds on" in sys_text
        assert "no unsupported technical modifiers" in sys_text
        assert "ethical safeguards" in sys_text
        assert "neutrality" in sys_text
        assert "guarantees hallucination-free" in sys_text
        assert "preserve citation scope" in sys_text
        assert "prefer omission over unsupported specificity" in sys_text
