"""
MARIS Claim-Level Evidence Verifier — Signature grounding & anti-hallucination layer.

Instead of trusting citation *presence* alone, this module:
    1. Splits a synthesized literature review into individual cited claims.
    2. Maps each claim's [N] citation tags to exact paper IDs & stored evidence chunks.
    3. Runs deterministic provenance checks:
         - Does every cited paper exist in the pool / database?
         - Do linked chunk IDs exist in SQLite / retrieved context?
         - What is the lexical & numeric evidence overlap against the actual passages?
    4. Runs a separate verification LLM (structured output) to classify each claim as:
         - supported
         - partially_supported
         - contradicted
         - insufficient_evidence
       and produces a corrected/hedged rewrite when overgeneralized or contradicted.
    5. Computes aggregate VerificationSummary metrics (support rate, contradiction rate,
       invalid citation rate, deterministic grounding rate).
"""

from __future__ import annotations

import hashlib
import logging
import re
from enum import Enum
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.agents.llm import get_fallback_llm, get_llm, invoke_with_resilience
from src.agents.state import AgentStatus, ResearchState, RetrievedChunk
from src.storage.database import MARISDatabase

logger = logging.getLogger(__name__)


# ── Strict Verification Schemas ──────────────────────────────────────


class VerdictLabel(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNVERIFIED = "unverified"


class ClaimDraft(BaseModel):
    """Atomic claim extracted from the synthesized review."""

    claim_id: str = Field(description="Deterministic short ID for the claim")
    claim_text: str = Field(description="Single factual claim sentence")
    citation_indices: list[int] = Field(default_factory=list, description="Referenced [N] citation numbers")
    paper_ids: list[str] = Field(default_factory=list, description="Resolved arXiv paper IDs")
    evidence_chunk_ids: list[str] = Field(default_factory=list, description="Matched chunk IDs")


class DeterministicCheckResult(BaseModel):
    """Non-LLM provenance checks performed directly against stored source passages."""

    citations_exist_in_db: bool = True
    evidence_chunks_found: int = 0
    invalid_paper_ids: list[str] = Field(default_factory=list)
    lexical_overlap: float = 0.0
    numeric_claims_matched: bool = True
    unmatched_numbers: list[str] = Field(default_factory=list)


class LLMVerdictSchema(BaseModel):
    """Structured output returned by the separate verification LLM call."""

    verdict: VerdictLabel = Field(description="Entailment verdict for the claim against the passages")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score in [0.0, 1.0]")
    rationale: str = Field(description="Brief evidence-grounded explanation citing passage details")
    corrected_claim: str = Field(
        default="",
        description="Hedged/corrected claim if partially_supported or contradicted; empty if fully supported",
    )


class ClaimVerification(BaseModel):
    """Complete claim verification record with deterministic + LLM evidence checks."""

    claim_id: str
    claim_text: str
    citation_indices: list[int] = Field(default_factory=list)
    paper_ids: list[str] = Field(default_factory=list)
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    verdict: VerdictLabel = VerdictLabel.INSUFFICIENT_EVIDENCE
    verification_method: str = Field(default="heuristic", description="'llm' | 'heuristic' | 'none'")
    fallback_used: bool = Field(default=False, description="True if secondary LLM provider handled the call")
    provider: str = Field(default="", description="LLM provider used ('groq', 'openai', or '')")
    error_category: Optional[str] = Field(default=None, description="Failure category when verification_method='none'")
    retry_attempted: bool = Field(default=False, description="True if strict JSON-only recovery retry was attempted")
    original_error: Optional[str] = Field(default=None, description="First failure message before recovery retry")
    retry_error: Optional[str] = Field(default=None, description="Failure message from strict JSON recovery retry")
    fallback_error: Optional[str] = Field(default=None, description="Failure message from secondary provider failover")
    confidence: float = 0.0
    rationale: str = ""
    corrected_claim: str = ""
    deterministic_checks: DeterministicCheckResult = Field(default_factory=DeterministicCheckResult)
    heuristic_diagnostic: Optional[dict[str, Any]] = Field(
        default=None,
        description="Supplementary lexical heuristic verdict (never masquerades as an LLM verdict)",
    )


class VerificationSummary(BaseModel):
    """Aggregate verification metrics for a single research run."""

    total_claims: int = 0
    supported: int = 0
    partially_supported: int = 0
    contradicted: int = 0
    insufficient_evidence: int = 0
    unverified: int = 0
    llm_verified_count: int = 0
    verification_coverage: float = 0.0
    unverified_rate: float = 0.0
    claim_support_rate: float = 0.0
    invalid_citation_rate: float = 0.0
    avg_lexical_overlap: float = 0.0
    avg_confidence: float = 0.0


# ── Prompt for Separate Verification LLM ─────────────────────────────

VERIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a strict scientific fact-checking verifier. Your job is to determine
whether the provided SOURCE PASSAGES entail, partially support, contradict, or fail to
support a single CLAIM from a literature review.

Verdict definitions:
- supported: Every factual detail (including numbers, scope, and comparisons) is directly backed by the passages.
- partially_supported: Core idea is supported, but the claim overgeneralizes, omits caveats, or adds minor unsupported details.
- contradicted: A passage explicitly states something opposite or incompatible with the claim.
- insufficient_evidence: Passages do not contain enough information to verify or refute the claim.

If the verdict is partially_supported or contradicted, provide a concise, accurately hedged `corrected_claim`.""",
        ),
        (
            "human",
            """CLAIM:
{claim_text}

SOURCE PASSAGES:
{passages_text}

Evaluate the claim strictly against the source passages:""",
        ),
    ]
)


STRICT_JSON_VERIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a strict scientific fact-checking verifier.
Return ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{{"verdict": "supported" | "partially_supported" | "contradicted" | "insufficient_evidence",
  "confidence": 0.0 to 1.0,
  "rationale": "short evidence-grounded explanation",
  "corrected_claim": "hedged rewrite or empty string"}}""",
        ),
        (
            "human",
            """CLAIM:
{claim_text}

SOURCE PASSAGES:
{passages_text}

Output ONLY the raw JSON object:""",
        ),
    ]
)


def _parse_strict_verdict_json(raw_text: str) -> LLMVerdictSchema:
    """Extract and validate a single JSON object against LLMVerdictSchema."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return LLMVerdictSchema.model_validate_json(cleaned)


# ── Helper Functions ─────────────────────────────────────────────────


_REF_SECTION_RE = re.compile(r"\n###?\s*(?:References|Bibliography|Works Cited).*", re.IGNORECASE | re.DOTALL)
_REF_ENTRY_RE = re.compile(r"\[(\d+)\]:?\s+.*?(?:arxiv\.org/abs/|arxiv\.org/pdf/|arXiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
_STOPWORDS = {
    "that", "this", "with", "from", "have", "been", "were", "their", "they",
    "which", "when", "where", "what", "will", "into", "more", "than", "also",
    "such", "both", "these", "those", "between", "through", "using", "based",
    "results", "paper", "study", "model", "models", "method", "methods", "approach",
}


def parse_reference_map(review: str) -> dict[int, str]:
    """Extract mapping of citation index [N] -> arXiv paper ID from the References section."""
    ref_map: dict[int, str] = {}
    match = _REF_SECTION_RE.search(review)
    ref_block = match.group(0) if match else review
    for num_str, arxiv_id in _REF_ENTRY_RE.findall(ref_block):
        clean_id = re.sub(r"v\d+$", "", arxiv_id)
        ref_map[int(num_str)] = clean_id
    return ref_map


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"\b[a-zA-Z]{4,}\b", text.lower()) if t not in _STOPWORDS}


def _extract_numbers(text: str) -> list[str]:
    """Extract meaningful percentages, decimals, and multipliers (e.g. '84.2%', '0.72', '12.5x')."""
    raw = re.findall(r"\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?x\b|\b\d+\.\d+(?=\b|[a-zA-Z])", text, re.IGNORECASE)
    return list(dict.fromkeys(raw))


def extract_atomic_claims(
    review: str,
    retrieved_chunks: list[RetrievedChunk],
    max_claims: int = 12,
) -> list[ClaimDraft]:
    """Split review body into individual cited claims and link best-matching source chunks."""
    body = _REF_SECTION_RE.sub("", review).strip()
    ref_map = parse_reference_map(review)

    # Split markdown lines into sentences while skipping headings and table dividers
    candidates: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|---") or stripped.startswith("---"):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        if re.match(r"^\[\d+\]:", stripped):
            continue
        # Remove markdown bullet prefix
        stripped = re.sub(r"^[-*•]\s+", "", stripped)
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\"])", stripped)
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) >= 25 and re.search(r"\[\d+\]", s_clean):
                candidates.append(s_clean)

    # Group retrieved chunks by normalized paper_id
    chunks_by_paper: dict[str, list[RetrievedChunk]] = {}
    for ch in retrieved_chunks:
        pid = re.sub(r"v\d+$", "", ch.paper_id.replace("arXiv:", "").strip())
        chunks_by_paper.setdefault(pid, []).append(ch)

    claims: list[ClaimDraft] = []
    for idx, sent in enumerate(candidates[:max_claims], start=1):
        cite_nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", sent)})
        paper_ids = [ref_map[n] for n in cite_nums if n in ref_map]

        # Score candidate chunks for this claim by token overlap
        claim_tokens = _content_tokens(sent)
        matched_chunks: list[tuple[float, str]] = []
        search_pool: list[RetrievedChunk] = []
        for pid in paper_ids:
            search_pool.extend(chunks_by_paper.get(pid, []))
        if not search_pool:
            search_pool = list(retrieved_chunks)

        for ch in search_pool:
            ch_tokens = _content_tokens(ch.text)
            if not claim_tokens or not ch_tokens:
                overlap = 0.0
            else:
                overlap = len(claim_tokens & ch_tokens) / len(claim_tokens)
            matched_chunks.append((overlap, ch.chunk_id))

        matched_chunks.sort(key=lambda x: x[0], reverse=True)
        top_chunk_ids = [cid for _, cid in matched_chunks[:3] if cid]
        claim_hash = hashlib.sha256(f"{idx}:{sent}".encode("utf-8")).hexdigest()[:10]

        claims.append(
            ClaimDraft(
                claim_id=f"c_{claim_hash}",
                claim_text=sent,
                citation_indices=cite_nums,
                paper_ids=paper_ids,
                evidence_chunk_ids=top_chunk_ids,
            )
        )

    return claims


def run_deterministic_checks(
    claim: ClaimDraft,
    chunk_lookup: dict[str, str],
    db: Optional[MARISDatabase] = None,
) -> DeterministicCheckResult:
    """Run fast, non-LLM provenance and grounding checks against actual stored passages."""
    invalid_pids: list[str] = []
    if claim.paper_ids and db is not None:
        for pid in claim.paper_ids:
            if not db.get_paper(pid):
                invalid_pids.append(pid)

    passages = [chunk_lookup[cid] for cid in claim.evidence_chunk_ids if cid in chunk_lookup]
    combined_text = " ".join(passages)

    claim_tokens = _content_tokens(claim.claim_text)
    passage_tokens = _content_tokens(combined_text)
    lexical_overlap = (
        len(claim_tokens & passage_tokens) / len(claim_tokens) if claim_tokens and passage_tokens else 0.0
    )

    nums = _extract_numbers(claim.claim_text)
    unmatched_nums = [n for n in nums if n.rstrip("%xX") not in combined_text]

    return DeterministicCheckResult(
        citations_exist_in_db=len(invalid_pids) == 0 and len(claim.paper_ids) > 0,
        evidence_chunks_found=len(passages),
        invalid_paper_ids=invalid_pids,
        lexical_overlap=round(lexical_overlap, 4),
        numeric_claims_matched=len(unmatched_nums) == 0,
        unmatched_numbers=unmatched_nums,
    )


def heuristic_verdict(det: DeterministicCheckResult) -> LLMVerdictSchema:
    """Deterministic fallback verdict when verification LLM is unavailable or disabled."""
    if det.evidence_chunks_found == 0 or not det.citations_exist_in_db:
        return LLMVerdictSchema(
            verdict=VerdictLabel.INSUFFICIENT_EVIDENCE,
            confidence=0.4,
            rationale="Cited paper or evidence passage could not be verified in local storage.",
        )
    if det.unmatched_numbers:
        return LLMVerdictSchema(
            verdict=VerdictLabel.PARTIALLY_SUPPORTED,
            confidence=0.55,
            rationale=f"Numeric values not found verbatim in linked passages: {', '.join(det.unmatched_numbers)}.",
        )
    if det.lexical_overlap >= 0.45:
        return LLMVerdictSchema(
            verdict=VerdictLabel.SUPPORTED,
            confidence=min(0.95, round(0.5 + det.lexical_overlap * 0.5, 2)),
            rationale=f"High lexical overlap ({det.lexical_overlap:.0%}) with linked source passages.",
        )
    if det.lexical_overlap >= 0.22:
        return LLMVerdictSchema(
            verdict=VerdictLabel.PARTIALLY_SUPPORTED,
            confidence=0.6,
            rationale=f"Moderate lexical overlap ({det.lexical_overlap:.0%}); claim may generalize beyond passage.",
        )
    return LLMVerdictSchema(
        verdict=VerdictLabel.INSUFFICIENT_EVIDENCE,
        confidence=0.45,
        rationale=f"Low lexical overlap ({det.lexical_overlap:.0%}) with linked passages.",
    )


def compute_verification_summary(results: list[ClaimVerification]) -> VerificationSummary:
    """Compute aggregate grounding KPIs from a list of claim verifications.

    Support rate is computed over verified claims (excluding `unverified` operational
    failures so provider/parsing errors do not silently distort grounding quality).
    """
    total = len(results)
    if total == 0:
        return VerificationSummary()

    supported = sum(1 for r in results if r.verdict == VerdictLabel.SUPPORTED)
    partial = sum(1 for r in results if r.verdict == VerdictLabel.PARTIALLY_SUPPORTED)
    contradicted = sum(1 for r in results if r.verdict == VerdictLabel.CONTRADICTED)
    insufficient = sum(1 for r in results if r.verdict == VerdictLabel.INSUFFICIENT_EVIDENCE)
    unverified = sum(1 for r in results if r.verdict == VerdictLabel.UNVERIFIED)
    llm_verified = sum(1 for r in results if r.verification_method == "llm")
    invalid_cites = sum(1 for r in results if not r.deterministic_checks.citations_exist_in_db)

    denom = total - unverified
    return VerificationSummary(
        total_claims=total,
        supported=supported,
        partially_supported=partial,
        contradicted=contradicted,
        insufficient_evidence=insufficient,
        unverified=unverified,
        llm_verified_count=llm_verified,
        verification_coverage=round(llm_verified / total, 4),
        unverified_rate=round(unverified / total, 4),
        claim_support_rate=round((supported + 0.5 * partial) / denom, 4) if denom > 0 else 0.0,
        invalid_citation_rate=round(invalid_cites / total, 4),
        avg_lexical_overlap=round(
            sum(r.deterministic_checks.lexical_overlap for r in results) / total, 4
        ),
        avg_confidence=round(sum(r.confidence for r in results) / total, 4),
    )


def verify_review_claims(
    review: str,
    retrieved_chunks: list[RetrievedChunk],
    db: Optional[MARISDatabase] = None,
    use_llm: bool = True,
    max_claims: int = 10,
    prefer_json_primary: bool = False,
) -> tuple[list[ClaimVerification], VerificationSummary]:
    """Run end-to-end claim-level verification on a literature review."""
    claims = extract_atomic_claims(review, retrieved_chunks, max_claims=max_claims)
    chunk_lookup = {ch.chunk_id: ch.text for ch in retrieved_chunks if ch.chunk_id}

    # Supplement chunk lookup from SQLite for provenance completeness
    if db is not None:
        for claim in claims:
            for cid in claim.evidence_chunk_ids:
                if cid not in chunk_lookup:
                    stored = db.get_chunk(cid)
                    if stored:
                        chunk_lookup[cid] = stored.get("text", "")

    structured_llm = None
    raw_llm = None
    if use_llm and claims:
        try:
            raw_llm = get_llm(temperature=0.0, max_tokens=1024)
            structured_llm = VERIFIER_PROMPT | raw_llm.with_structured_output(LLMVerdictSchema)
        except Exception as e:
            logger.warning(f"[Verifier] Could not initialize verification LLM ({e}); marking claims unverified.")

    from src.agents.llm import classify_error
    from src.config import get_settings

    settings = get_settings()
    results: list[ClaimVerification] = []

    for claim in claims:
        det = run_deterministic_checks(claim, chunk_lookup, db=db)
        diag = heuristic_verdict(det).model_dump(mode="json")

        verdict_obj: Optional[LLMVerdictSchema] = None
        verification_method = "heuristic"
        fallback_used = False
        provider = ""
        error_category: Optional[str] = None
        retry_attempted = False
        original_error: Optional[str] = None
        retry_error: Optional[str] = None
        fallback_error: Optional[str] = None

        if use_llm and det.evidence_chunks_found > 0:
            if structured_llm is None:
                verification_method = "none"
                error_category = "llm_unavailable"
            else:
                passages_text = "\n\n---\n\n".join(
                    f"[Chunk {cid}]\n{chunk_lookup[cid][:900]}"
                    for cid in claim.evidence_chunk_ids
                    if cid in chunk_lookup
                )
                payload = {"claim_text": claim.claim_text, "passages_text": passages_text}

                # Step 1: Primary provider ONLY (do NOT let fallback mask malformed output)
                try:
                    if prefer_json_primary and raw_llm is not None:
                        strict_chain = STRICT_JSON_VERIFIER_PROMPT | raw_llm
                        res = invoke_with_resilience(
                            strict_chain,
                            payload,
                            fallback_chain_factory=None,
                            max_attempts=1,
                            timeout_seconds=45.0,
                            provider=settings.primary_llm_provider,
                            model=settings.primary_llm_model,
                        )
                        raw_content = getattr(res.response, "content", str(res.response))
                        verdict_obj = _parse_strict_verdict_json(raw_content)
                    else:
                        res = invoke_with_resilience(
                            structured_llm,
                            payload,
                            fallback_chain_factory=None,
                            max_attempts=2,
                            timeout_seconds=45.0,
                            provider=settings.primary_llm_provider,
                            model=settings.primary_llm_model,
                        )
                        verdict_obj = res.response
                    verification_method = "llm"
                    fallback_used = False
                    provider = res.provider_used
                except Exception as primary_exc:
                    cat = classify_error(primary_exc)
                    error_category = cat.value
                    original_error = str(primary_exc)[:300]

                    # Step 2: Same-provider strict JSON-only recovery ONLY on MALFORMED_OUTPUT
                    if error_category == "malformed" and raw_llm is not None:
                        retry_attempted = True
                        try:
                            strict_chain = STRICT_JSON_VERIFIER_PROMPT | raw_llm
                            retry_res = invoke_with_resilience(
                                strict_chain,
                                payload,
                                fallback_chain_factory=None,
                                max_attempts=1,
                                timeout_seconds=45.0,
                                provider=settings.primary_llm_provider,
                                model=settings.primary_llm_model,
                            )
                            raw_content = getattr(retry_res.response, "content", str(retry_res.response))
                            verdict_obj = _parse_strict_verdict_json(raw_content)
                            verification_method = "llm"
                            fallback_used = False
                            provider = retry_res.provider_used
                        except Exception as re_exc:
                            retry_error = str(re_exc)[:300]

                    # Step 3: Provider failover ONLY after same-provider retry fails (or transient/rate_limit)
                    if verdict_obj is None and error_category in ("malformed", "transient", "rate_limit"):
                        try:
                            fb_llm = get_fallback_llm(temperature=0.0, max_tokens=1024)
                            fb_chain = VERIFIER_PROMPT | fb_llm.with_structured_output(LLMVerdictSchema)
                            fb_res = invoke_with_resilience(
                                fb_chain,
                                payload,
                                fallback_chain_factory=None,
                                max_attempts=1,
                                timeout_seconds=45.0,
                                provider=settings.fallback_llm_provider,
                                model=settings.fallback_llm_model,
                            )
                            verdict_obj = fb_res.response
                            verification_method = "llm"
                            fallback_used = True
                            provider = fb_res.provider_used
                        except Exception as fb_exc:
                            fallback_error = str(fb_exc)[:300]

                    if verdict_obj is None:
                        logger.warning(
                            f"[Verifier] LLM verdict failed for {claim.claim_id} "
                            f"({error_category}, retry_attempted={retry_attempted}); marking UNVERIFIED."
                        )
                        results.append(
                            ClaimVerification(
                                claim_id=claim.claim_id,
                                claim_text=claim.claim_text,
                                citation_indices=claim.citation_indices,
                                paper_ids=claim.paper_ids,
                                evidence_chunk_ids=claim.evidence_chunk_ids,
                                verdict=VerdictLabel.UNVERIFIED,
                                verification_method="none",
                                fallback_used=False,
                                provider="",
                                error_category=error_category,
                                retry_attempted=retry_attempted,
                                original_error=original_error,
                                retry_error=retry_error,
                                fallback_error=fallback_error,
                                confidence=0.0,
                                rationale=f"Verification failed ({error_category}); not silently replaced by heuristic.",
                                corrected_claim="",
                                deterministic_checks=det,
                                heuristic_diagnostic=diag,
                            )
                        )
                        continue

        if verdict_obj is None and use_llm and det.evidence_chunks_found > 0:
            results.append(
                ClaimVerification(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    citation_indices=claim.citation_indices,
                    paper_ids=claim.paper_ids,
                    evidence_chunk_ids=claim.evidence_chunk_ids,
                    verdict=VerdictLabel.UNVERIFIED,
                    verification_method="none",
                    fallback_used=False,
                    provider="",
                    error_category=error_category or "llm_unavailable",
                    confidence=0.0,
                    rationale="Verification LLM unavailable; recorded as unverified.",
                    corrected_claim="",
                    deterministic_checks=det,
                    heuristic_diagnostic=diag,
                )
            )
            continue

        if verdict_obj is None:
            verdict_obj = heuristic_verdict(det)
            verification_method = "heuristic"

        results.append(
            ClaimVerification(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                citation_indices=claim.citation_indices,
                paper_ids=claim.paper_ids,
                evidence_chunk_ids=claim.evidence_chunk_ids,
                verdict=verdict_obj.verdict,
                verification_method=verification_method,
                fallback_used=fallback_used,
                provider=provider,
                error_category=error_category,
                retry_attempted=retry_attempted,
                original_error=original_error,
                retry_error=retry_error,
                fallback_error=fallback_error,
                confidence=verdict_obj.confidence,
                rationale=verdict_obj.rationale,
                corrected_claim=verdict_obj.corrected_claim,
                deterministic_checks=det,
                heuristic_diagnostic=diag if verification_method == "llm" else None,
            )
        )

    return results, compute_verification_summary(results)


def verifier_node(state: ResearchState) -> dict[str, Any]:
    """LangGraph node: perform claim-level evidence verification on the review."""
    if not state.enable_verification:
        return {
            "agent_trace": [
                AgentStatus(node_name="Verifier", status="completed", message="Verification disabled for this run.")
            ],
            "current_step": "complete",
        }

    logger.info("[Verifier] Running claim-level evidence verification...")
    db = MARISDatabase()
    results, summary = verify_review_claims(
        review=state.literature_review,
        retrieved_chunks=state.retrieved_chunks,
        db=db,
        use_llm=True,
        prefer_json_primary=True,
    )

    serialized = [r.model_dump(mode="json") for r in results]
    summary_dict = summary.model_dump(mode="json")

    if state.session_id and serialized:
        try:
            db.save_claim_verifications(state.session_id, serialized)
        except Exception as e:
            logger.warning(f"[Verifier] Failed to persist claims: {e}")

    msg = (
        f"Verified {summary.total_claims} claims — "
        f"{summary.supported} supported, {summary.partially_supported} partial, "
        f"{summary.contradicted} contradicted, {summary.insufficient_evidence} insufficient "
        f"(support rate: {summary.claim_support_rate:.0%})"
    )
    logger.info(f"[Verifier] {msg}")

    return {
        "verified_claims": serialized,
        "verification_summary": summary_dict,
        "agent_trace": [
            AgentStatus(node_name="Verifier", status="completed", message=msg)
        ],
        "current_step": "complete",
    }
