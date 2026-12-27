"""
MARIS LLM Factory — Provider initialization with resilience, failover & cost tracking.

Supports Groq (primary, fast + low-cost) and OpenAI (fallback, high quality).

Resilience features:
    - Error classification (transient, rate_limit, malformed_output, permanent)
    - Exponential backoff retry on retryable runtime errors (including HTTP 429)
    - Automatic generation-time provider failover
    - Per-provider CircuitBreaker (CLOSED / OPEN / HALF_OPEN)
    - Per-call timeout enforcement
    - Token & USD cost estimation
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings

logger = logging.getLogger(__name__)


# ── Error Classification ─────────────────────────────────────────────


class ErrorCategory(str, Enum):
    """Distinct failure modes requiring different recovery strategies."""

    TRANSIENT = "transient"            # Network blip, 5xx, timeout
    RATE_LIMIT = "rate_limit"          # HTTP 429 / quota / tokens-per-minute
    MALFORMED_OUTPUT = "malformed"     # JSON / Pydantic validation failure
    PERMANENT = "permanent"            # Auth error, invalid model, bad request


def classify_error(exc: BaseException) -> ErrorCategory:
    """Classify an exception so retry/failover logic reacts appropriately."""
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()

    if any(k in msg or k in cls_name for k in ("429", "rate limit", "ratelimit", "too many requests", "quota")):
        return ErrorCategory.RATE_LIMIT
    if any(k in msg or k in cls_name for k in ("validation", "json", "parse", "outputparser", "schema")):
        return ErrorCategory.MALFORMED_OUTPUT
    if any(k in msg or k in cls_name for k in ("401", "403", "invalid api key", "authentication", "not found", "404")):
        return ErrorCategory.PERMANENT
    if isinstance(exc, (ConnectionError, TimeoutError, FuturesTimeoutError, OSError)) or any(
        k in msg or k in cls_name for k in ("timeout", "500", "502", "503", "504", "connection", "reset", "overloaded")
    ):
        return ErrorCategory.TRANSIENT
    return ErrorCategory.PERMANENT


# ── Circuit Breaker ──────────────────────────────────────────────────


class CircuitBreaker:
    """Lightweight thread-safe circuit breaker per LLM provider.

    States:
        CLOSED    -> Normal operation; failures increment counter.
        OPEN      -> Fast-fail until ``recovery_timeout`` seconds elapse.
        HALF_OPEN -> Allow one probe request to test recovery.
    """

    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 60.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def allow_request(self, key: str) -> bool:
        with self._lock:
            opened_at = self._opened_at.get(key)
            if opened_at is None:
                return True
            if time.monotonic() - opened_at >= self.recovery_timeout:
                # Half-open: let one probe through
                return True
            return False

    def record_success(self, key: str) -> None:
        with self._lock:
            self._failures[key] = 0
            self._opened_at.pop(key, None)

    def record_failure(self, key: str) -> None:
        with self._lock:
            count = self._failures.get(key, 0) + 1
            self._failures[key] = count
            if count >= self.failure_threshold:
                self._opened_at[key] = time.monotonic()
                logger.warning(f"[CircuitBreaker] Provider '{key}' OPENED after {count} consecutive failures.")

    def status(self, key: str) -> str:
        with self._lock:
            opened_at = self._opened_at.get(key)
            if opened_at is None:
                return "closed"
            if time.monotonic() - opened_at >= self.recovery_timeout:
                return "half_open"
            return "open"


_circuit_breaker = CircuitBreaker()


def get_circuit_breaker() -> CircuitBreaker:
    """Return the shared provider circuit breaker."""
    return _circuit_breaker


# ── Cost Estimation ──────────────────────────────────────────────────

# Approximate USD per 1M tokens (input, output)
_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.08, 0.30),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5.4-nano": (0.15, 0.60),
    "gpt-5.4": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> float:
    """Estimate USD cost for an LLM call based on model pricing table."""
    in_price, out_price = _MODEL_PRICING.get(model, (0.50, 1.50))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0


def extract_token_usage(response: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from a LangChain response."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        p = int(usage.get("input_tokens", 0) or 0)
        c = int(usage.get("output_tokens", 0) or 0)
        t = int(usage.get("total_tokens", p + c) or (p + c))
        return p, c, t
    return 0, 0, 0


@dataclass
class ResilienceResult:
    """Wrapper returned by ``invoke_with_resilience``."""

    response: Any
    provider_used: str
    model_used: str
    attempts: int
    used_fallback: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    error_category: str | None = None


# ── Legacy init retry decorator ──────────────────────────────────────

_RETRY_DECORATOR = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
    reraise=True,
)


@_RETRY_DECORATOR
def _create_llm(
    provider: str,
    model: str,
    api_key: str,
    temperature: float = 0.1,
    max_tokens: int = 4096,
) -> BaseChatModel:
    """Create a LangChain chat model instance for the given provider."""
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: '{provider}'. Use 'groq' or 'openai'.")


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4096,
) -> BaseChatModel:
    """Get an LLM instance with automatic initialization-time fallback."""
    settings = get_settings()

    if provider is None:
        provider = settings.primary_llm_provider
    if model is None:
        model = (
            settings.primary_llm_model
            if provider == settings.primary_llm_provider
            else settings.fallback_llm_model
        )

    api_key = settings.groq_api_key if provider == "groq" else settings.openai_api_key
    logger.info(f"Initializing LLM: provider={provider}, model={model}")

    try:
        return _create_llm(provider, model, api_key, temperature, max_tokens)
    except Exception as e:
        fb_provider = settings.fallback_llm_provider
        fb_model = settings.fallback_llm_model
        fb_key = settings.groq_api_key if fb_provider == "groq" else settings.openai_api_key

        if fb_provider != provider:
            logger.warning(
                f"Primary LLM ({provider}/{model}) failed: {e}. "
                f"Falling back to {fb_provider}/{fb_model}."
            )
            return _create_llm(fb_provider, fb_model, fb_key, temperature, max_tokens)
        raise


def get_fallback_llm(temperature: float = 0.1, max_tokens: int = 4096) -> BaseChatModel:
    """Get the configured fallback LLM instance."""
    settings = get_settings()
    return get_llm(
        provider=settings.fallback_llm_provider,
        model=settings.fallback_llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _invoke_with_timeout(chain: Any, input_data: Any, timeout_seconds: float) -> Any:
    """Invoke a LangChain runnable with a hard wall-clock timeout."""
    if timeout_seconds <= 0:
        return chain.invoke(input_data)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(chain.invoke, input_data)
        return future.result(timeout=timeout_seconds)


def invoke_with_retry(chain, input_data, max_attempts: int = 3, base_delay: float = 1.0):
    """Invoke a LangChain runnable with classified exponential backoff retries."""
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return chain.invoke(input_data)
        except Exception as exc:
            last_exc = exc
            category = classify_error(exc)
            if category in (ErrorCategory.PERMANENT, ErrorCategory.MALFORMED_OUTPUT) or attempt >= max_attempts:
                raise
            delay = min(base_delay * (2 ** (attempt - 1)), 20.0)
            logger.warning(
                f"[LLM Retry] Attempt {attempt}/{max_attempts} failed ({category.value}): {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
    raise last_exc  # pragma: no cover


def invoke_with_resilience(
    chain: Any,
    input_data: Any,
    fallback_chain_factory: Callable[[], Any] | None = None,
    max_attempts: int = 2,
    base_delay: float = 1.0,
    timeout_seconds: float = 90.0,
    provider: str | None = None,
    model: str | None = None,
) -> ResilienceResult:
    """Invoke a chain with circuit breaker, timeout, classified retry & failover."""
    settings = get_settings()
    primary_provider = provider or settings.primary_llm_provider
    primary_model = model or settings.primary_llm_model
    breaker = get_circuit_breaker()

    last_exc: BaseException | None = None
    last_category: ErrorCategory | None = None
    attempts = 0

    if breaker.allow_request(primary_provider):
        for attempt in range(1, max_attempts + 1):
            attempts += 1
            try:
                response = _invoke_with_timeout(chain, input_data, timeout_seconds)
                breaker.record_success(primary_provider)
                p_tok, c_tok, t_tok = extract_token_usage(response)
                return ResilienceResult(
                    response=response,
                    provider_used=primary_provider,
                    model_used=primary_model,
                    attempts=attempts,
                    used_fallback=False,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    cost_usd=estimate_cost_usd(primary_model, p_tok, c_tok),
                )
            except Exception as exc:
                last_exc = exc
                last_category = classify_error(exc)
                if last_category in (ErrorCategory.TRANSIENT, ErrorCategory.RATE_LIMIT):
                    breaker.record_failure(primary_provider)
                # Do NOT trip provider circuit breaker on MALFORMED_OUTPUT (model output quality != outage)
                if last_category in (ErrorCategory.PERMANENT, ErrorCategory.MALFORMED_OUTPUT) or attempt >= max_attempts:
                    break
                delay = min(base_delay * (2 ** (attempt - 1)), 20.0)
                logger.warning(
                    f"[LLM] {primary_provider}/{primary_model} attempt {attempt}/{max_attempts} "
                    f"failed ({last_category.value}): {exc}. Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
    else:
        logger.warning(f"[CircuitBreaker] Skipping primary provider '{primary_provider}' (OPEN).")

    # Generation-time failover to secondary provider
    if fallback_chain_factory is not None:
        fb_provider = settings.fallback_llm_provider
        fb_model = settings.fallback_llm_model
        if breaker.allow_request(fb_provider):
            try:
                attempts += 1
                logger.warning(
                    f"[LLM Failover] Switching from {primary_provider}/{primary_model} "
                    f"to {fb_provider}/{fb_model} (reason: {last_category})"
                )
                fb_chain = fallback_chain_factory()
                response = _invoke_with_timeout(fb_chain, input_data, timeout_seconds)
                breaker.record_success(fb_provider)
                p_tok, c_tok, t_tok = extract_token_usage(response)
                return ResilienceResult(
                    response=response,
                    provider_used=fb_provider,
                    model_used=fb_model,
                    attempts=attempts,
                    used_fallback=True,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    cost_usd=estimate_cost_usd(fb_model, p_tok, c_tok),
                    error_category=last_category.value if last_category else None,
                )
            except Exception as fb_exc:
                breaker.record_failure(fb_provider)
                raise fb_exc from last_exc

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Circuit breaker open for provider '{primary_provider}' and no fallback available.")
