"""
schemas.py — All Pydantic v2 data contracts for Agent6.
No free-form dicts are ever passed between components;
everything is validated through these models.
"""
from __future__ import annotations

import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# LLM Tier routing
# ---------------------------------------------------------------------------

class LLMTier(str, Enum):
    TINY  = "TINY"   # gemini-2.0-flash-lite  — cheap classification calls
    LARGE = "LARGE"  # gemini-2.0-flash        — perception, normal decisions
    HUGE  = "HUGE"   # gpt-4o                  — very large contexts


# ---------------------------------------------------------------------------
# Memory schemas
# ---------------------------------------------------------------------------

class MemoryEntry(BaseModel):
    """A single entry in the persistent memory store."""
    key: str
    value: str
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    tags: list[str] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.utcnow().isoformat()
    )


class MemoryClassification(BaseModel):
    """LLM output from the TINY-tier memory classification call."""
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    key: str
    tags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Goal / Perception schemas
# ---------------------------------------------------------------------------

class Goal(BaseModel):
    """A single, atomic, bounded sub-goal extracted from the user query."""
    id: str
    description: str
    status: Literal["pending", "in_progress", "done", "failed"] = "pending"
    artifact_handle: Optional[str] = None  # set if result is stored as artifact
    result: Optional[str] = None           # final result text (may be [artifact:XXX])
    needs_artifact: bool = False           # hint: result expected to be large


class PerceptionOutput(BaseModel):
    """Full output from the Perception module."""
    goals: list[Goal]
    relevant_memory_keys: list[str] = Field(default_factory=list)
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Decision schemas
# ---------------------------------------------------------------------------

class ToolCall(BaseModel):
    """A single MCP tool invocation."""
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class DecisionOutput(BaseModel):
    """
    Output from the Decision module.
    Exactly ONE of (tool_call, answer) is non-None, matching `kind`.
    """
    kind: Literal["tool_call", "final_answer"]
    tool_call: Optional[ToolCall] = None
    answer: Optional[str] = None
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Action schemas
# ---------------------------------------------------------------------------

class ActionResult(BaseModel):
    """Result from executing a single MCP tool call."""
    success: bool
    result: str                    # raw text OR "[artifact:HANDLE]" if large
    artifact_handle: Optional[str] = None
    tool_name: str = ""
    error: Optional[str] = None
