"""
artifact_store.py — Content-addressable flat-file store for large payloads.

Large results (> 4 KB) from MCP tools are saved here so the context window
stays small.  Each artifact is stored as artifacts/<sha256[:12]>.txt and
referenced everywhere as "[artifact:HANDLE]".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ARTIFACT_DIR = Path("artifacts")
LARGE_THRESHOLD_BYTES = 4096  # 4 KB


def _ensure_dir() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save(content: str | bytes) -> str:
    """Persist *content* and return its short SHA-256 handle."""
    _ensure_dir()
    if isinstance(content, str):
        content_bytes = content.encode("utf-8")
    else:
        content_bytes = content
    handle = hashlib.sha256(content_bytes).hexdigest()[:12]
    (ARTIFACT_DIR / f"{handle}.txt").write_bytes(content_bytes)
    return handle


def load(handle: str) -> str:
    """Load artifact content by its handle. Raises FileNotFoundError if missing."""
    filepath = ARTIFACT_DIR / f"{handle}.txt"
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found: {handle}")
    return filepath.read_text(encoding="utf-8")


def exists(handle: str) -> bool:
    return (ARTIFACT_DIR / f"{handle}.txt").exists()


def list_all() -> list[dict]:
    """Return metadata for all stored artifacts."""
    _ensure_dir()
    return [
        {"handle": f.stem, "size_bytes": f.stat().st_size, "path": str(f)}
        for f in sorted(ARTIFACT_DIR.glob("*.txt"))
    ]


# ---------------------------------------------------------------------------
# Handle helpers (used throughout the pipeline)
# ---------------------------------------------------------------------------

def is_artifact_handle(text: str) -> bool:
    """Check whether *text* is an artifact reference like [artifact:abc123def456]."""
    return (
        isinstance(text, str)
        and text.startswith("[artifact:")
        and text.endswith("]")
    )


def extract_handle(text: str) -> str:
    """Parse the handle from '[artifact:HANDLE]'."""
    return text[len("[artifact:"):-1]


def make_handle_ref(handle: str) -> str:
    """Create a handle reference string."""
    return f"[artifact:{handle}]"
