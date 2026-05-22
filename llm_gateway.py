"""
llm_gateway.py — Unified LLM routing with tier awareness and structured output.

Tier mapping & fallback chain
------------------------------
TINY / LARGE tier (structured reasoning calls):
  1st  →  gemini-2.0-flash         (primary; fast & capable)
  2nd  →  groq/llama-3.3-70b       (fallback on Gemini quota/rate-limit)
  3rd  →  gemini-1.5-flash-8b      (final fallback; separate free-tier quota)

HUGE tier (very large context calls):
  1st  →  groq/llama-3.3-70b       (ultra-fast; primary for HUGE)
  2nd  →  gemini-1.5-flash-8b      (fallback on Groq quota/rate-limit)
  3rd  →  gemini-2.0-flash         (last resort)

Uses the modern `google-genai` SDK (replaces deprecated `google-generativeai`).
Groq is accessed via its OpenAI-compatible REST API using the `openai` SDK.
All calls return a validated Pydantic v2 model instance; no raw dicts leak out.

Quota errors (429 / RESOURCE_EXHAUSTED) immediately trigger the next provider
in the fallback chain — no point waiting for a daily-quota-exhausted provider.
Transient 503 errors are retried (up to _MAX_TRANSIENT_RETRIES) before
falling through to the next provider.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Type, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from openai import OpenAI
from pydantic import BaseModel

from schemas import LLMTier

load_dotenv()

T = TypeVar("T", bound=BaseModel)

# ---------------------------------------------------------------------------
# Model assignments
# ---------------------------------------------------------------------------

# Primary Gemini model (TINY / LARGE)
_GEMINI_PRIMARY   = "gemini-2.0-flash"
# Final-fallback Gemini model — has its own separate free-tier quota
_GEMINI_FALLBACK  = "gemini-1.5-flash-8b"
# Groq model (HUGE primary + TINY/LARGE first-fallback)
_GROQ_MODEL       = "llama-3.3-70b-versatile"

# Keep TIER_MODELS for external consumers that read it
TIER_MODELS: dict[LLMTier, str] = {
    LLMTier.TINY:  _GEMINI_PRIMARY,
    LLMTier.LARGE: _GEMINI_PRIMARY,
    LLMTier.HUGE:  _GROQ_MODEL,
}

_MAX_TRANSIENT_RETRIES = 2   # retries for 503 / transient errors within one provider
_RETRY_BASE_DELAY      = 3   # seconds (exponential backoff base)

# ---------------------------------------------------------------------------
# Provider initialisation
# ---------------------------------------------------------------------------

_gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
_openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Groq exposes an OpenAI-compatible endpoint — reuse the openai SDK
_groq = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


# ---------------------------------------------------------------------------
# Custom exception for quota exhaustion (triggers provider switch)
# ---------------------------------------------------------------------------

class QuotaExceededError(Exception):
    """Raised when a provider's quota or rate-limit is fully exhausted."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_markdown(text: str) -> str:
    """Remove ```json … ``` fences that some models add."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _is_quota_error(err_str: str) -> bool:
    """Return True when the error clearly indicates exhausted quota (not transient)."""
    quota_markers = [
        "RESOURCE_EXHAUSTED",
        "exceeded your current quota",
        "limit: 0",
        "GenerateRequestsPerDay",
    ]
    return any(m in err_str for m in quota_markers)


def _is_transient_error(err_str: str) -> bool:
    """Return True for transient errors worth retrying on the same provider."""
    return "503" in err_str or "Service Unavailable" in err_str


def _gemini_call(prompt: str, response_model: Type[T], model: str) -> T:
    """
    Call a Gemini model and return a validated *response_model* instance.

    Raises
    ------
    QuotaExceededError  if a quota/rate-limit is hit (caller should switch provider).
    RuntimeError        for other unrecoverable errors.
    """
    schema_str = json.dumps(response_model.model_json_schema(), indent=2)

    full_prompt = (
        f"{prompt}\n\n"
        "IMPORTANT: Respond with ONLY valid JSON that exactly matches the schema below. "
        "No markdown fences, no extra keys, no explanation — pure JSON only.\n\n"
        f"Schema:\n{schema_str}"
    )

    last_exc: Exception | None = None
    for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
        try:
            response = _gemini.models.generate_content(
                model=model,
                contents=full_prompt,
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw  = _strip_markdown(response.text)
            data = json.loads(raw)
            return response_model.model_validate(data)

        except Exception as exc:
            last_exc  = exc
            err_str   = str(exc)

            if _is_quota_error(err_str) or "429" in err_str:
                # Daily/rate quota gone — no point retrying this provider
                raise QuotaExceededError(f"Gemini [{model}] quota exhausted: {exc}") from exc

            if _is_transient_error(err_str):
                wait = _RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [retry] Gemini [{model}] transient error "
                      f"(attempt {attempt+1}/{_MAX_TRANSIENT_RETRIES+1}), "
                      f"retrying in {wait}s…")
                time.sleep(wait)
            else:
                raise  # unexpected error — propagate immediately

    raise RuntimeError(f"Gemini [{model}] failed after retries: {last_exc}")


def _groq_call(prompt: str, response_model: Type[T]) -> T:
    """
    Call Groq's OpenAI-compatible endpoint and return a validated model instance.

    Raises
    ------
    QuotaExceededError  if a rate-limit is hit (caller should switch provider).
    RuntimeError        for other unrecoverable errors.
    """
    schema_str = json.dumps(response_model.model_json_schema(), indent=2)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise AI assistant. "
                "Always respond with ONLY valid JSON matching the schema provided. "
                "No markdown, no explanation — just JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{prompt}\n\n"
                f"Respond with JSON matching this schema:\n{schema_str}"
            ),
        },
    ]

    last_exc: Exception | None = None
    for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
        try:
            response = _groq.chat.completions.create(
                model=_GROQ_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            raw  = _strip_markdown(response.choices[0].message.content)
            data = json.loads(raw)
            return response_model.model_validate(data)

        except Exception as exc:
            last_exc = exc
            err_str  = str(exc)

            if "429" in err_str or "rate_limit" in err_str.lower():
                raise QuotaExceededError(f"Groq quota exhausted: {exc}") from exc

            if _is_transient_error(err_str):
                wait = _RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [retry] Groq transient error "
                      f"(attempt {attempt+1}/{_MAX_TRANSIENT_RETRIES+1}), "
                      f"retrying in {wait}s…")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Groq call failed after retries: {last_exc}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    response_model: Type[T],
    tier: LLMTier = LLMTier.LARGE,
) -> T:
    """
    Route an LLM call through a provider chain based on *tier*, with automatic
    fallback when quota is exhausted.

    Fallback chains
    ---------------
    TINY / LARGE:
        gemini-2.0-flash  →  Groq llama-3.3-70b  →  gemini-1.5-flash-8b

    HUGE:
        Groq llama-3.3-70b  →  gemini-1.5-flash-8b  →  gemini-2.0-flash

    Parameters
    ----------
    prompt         : Full prompt text.
    response_model : Pydantic v2 model class describing the expected JSON shape.
    tier           : TINY / LARGE → start with Gemini; HUGE → start with Groq.
    """
    if tier in (LLMTier.TINY, LLMTier.LARGE):
        # ── Step 1: try primary Gemini model ─────────────────────────────
        try:
            return _gemini_call(prompt, response_model, _GEMINI_PRIMARY)
        except QuotaExceededError as e:
            print(f"  [fallback-1] Gemini primary quota hit → switching to Groq. ({e})")

        # ── Step 2: try Groq ─────────────────────────────────────────────
        try:
            return _groq_call(prompt, response_model)
        except QuotaExceededError as e:
            print(f"  [fallback-2] Groq quota hit → switching to gemini-1.5-flash-8b. ({e})")

        # ── Step 3: final fallback — gemini-1.5-flash-8b ─────────────────
        print("  [fallback-3] Using gemini-1.5-flash-8b as last resort.")
        return _gemini_call(prompt, response_model, _GEMINI_FALLBACK)

    else:  # LLMTier.HUGE
        # ── Step 1: try Groq (fastest for large contexts) ────────────────
        try:
            return _groq_call(prompt, response_model)
        except QuotaExceededError as e:
            print(f"  [fallback-1] Groq quota hit → switching to gemini-1.5-flash-8b. ({e})")

        # ── Step 2: try gemini-1.5-flash-8b ──────────────────────────────
        try:
            return _gemini_call(prompt, response_model, _GEMINI_FALLBACK)
        except QuotaExceededError as e:
            print(f"  [fallback-2] gemini-1.5-flash-8b quota hit → switching to gemini-2.0-flash. ({e})")

        # ── Step 3: final fallback — gemini-2.0-flash ────────────────────
        print("  [fallback-3] Using gemini-2.0-flash as last resort for HUGE tier.")
        return _gemini_call(prompt, response_model, _GEMINI_PRIMARY)
