"""
memory.py — Typed persistent memory service.

Storage format : state/memory.json  (plain JSON array of MemoryEntry dicts)
Write path     : LLM classification (TINY tier) → assigns kind + tags → appends
Read path      : Fast keyword search (no LLM) → returns matching MemoryEntry list

Cross-run persistence is the key feature enabling Query C (mom's birthday test).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import llm_gateway
from schemas import LLMTier, MemoryClassification, MemoryEntry

STATE_DIR   = Path("state")
MEMORY_FILE = STATE_DIR / "memory.json"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_dir() -> None:
    STATE_DIR.mkdir(exist_ok=True)


def _load_all() -> list[MemoryEntry]:
    _ensure_dir()
    if not MEMORY_FILE.exists():
        return []
    try:
        raw = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        return [MemoryEntry(**entry) for entry in raw]
    except Exception:
        return []


def _save_all(entries: list[MemoryEntry]) -> None:
    _ensure_dir()
    data = [e.model_dump() for e in entries]
    MEMORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Public read API  (no LLM — fast keyword search)
# ---------------------------------------------------------------------------

def search(query: str, max_results: int = 6) -> list[MemoryEntry]:
    """
    Return up to *max_results* memory entries ranked by keyword overlap with *query*.
    Runs entirely in Python — no LLM call, no latency.
    """
    entries = _load_all()
    query_words = set(query.lower().split())

    scored: list[tuple[int, MemoryEntry]] = []
    for entry in entries:
        text = f"{entry.key} {entry.value} {' '.join(entry.tags)}".lower()
        score = sum(1 for word in query_words if word in text)
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in scored[:max_results]]


def get(key: str) -> Optional[MemoryEntry]:
    """Retrieve a specific memory entry by exact key."""
    for entry in _load_all():
        if entry.key == key:
            return entry
    return None


def get_all() -> list[MemoryEntry]:
    """Return all memory entries (for inspection / debugging)."""
    return _load_all()


# ---------------------------------------------------------------------------
# Public write API
# ---------------------------------------------------------------------------

def write(value: str, key: Optional[str] = None) -> MemoryEntry:
    """
    Persist *value* to memory.  Uses a TINY-tier LLM call to classify the
    entry (kind, canonical key, tags).  Falls back gracefully if the call fails.
    """
    prompt = (
        "Classify the following memory entry.\n\n"
        f"Value: {value}\n"
        f"Suggested key (if provided): {key or 'none — please suggest one'}\n\n"
        "Classify as EXACTLY one of:\n"
        "  fact         — factual information about the world or the user\n"
        "  preference   — user preference, setting, or style choice\n"
        "  tool_outcome — result from a tool call (search result, fetched page, etc.)\n"
        "  scratchpad   — temporary working notes, intermediate reasoning\n\n"
        "Also suggest a short snake_case key (max 5 words) and 1–3 relevant tags."
    )

    try:
        classification = llm_gateway.call_llm(
            prompt, MemoryClassification, LLMTier.TINY
        )
        final_key = key or classification.key
        kind       = classification.kind
        tags       = classification.tags
    except Exception:
        # Graceful degradation — never let memory failure crash the agent
        final_key = key or value[:40].lower().replace(" ", "_")
        kind       = "scratchpad"
        tags       = []

    return _upsert(final_key, value, kind, tags)


def write_direct(
    key: str,
    value: str,
    kind: str,
    tags: Optional[list[str]] = None,
) -> MemoryEntry:
    """
    Persist a memory entry directly, bypassing LLM classification.
    Used by the action loop for tool_outcome entries where we already know the kind.
    """
    return _upsert(key, value, kind, tags or [])


# ---------------------------------------------------------------------------
# Internal upsert helper
# ---------------------------------------------------------------------------

def _upsert(
    key: str,
    value: str,
    kind: str,
    tags: list[str],
) -> MemoryEntry:
    entry = MemoryEntry(key=key, value=value, kind=kind, tags=tags)  # type: ignore[arg-type]
    entries = _load_all()

    for i, existing in enumerate(entries):
        if existing.key == key:
            entries[i] = entry
            _save_all(entries)
            return entry

    entries.append(entry)
    _save_all(entries)
    return entry
