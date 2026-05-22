"""
decision.py — Single-goal action-selection engine.

For ONE goal, Decision returns EXACTLY ONE of:
  • kind="tool_call"     — a single structured MCP tool invocation
  • kind="final_answer"  — a complete text answer

Tier logic
----------
LARGE tier (Gemini) for normal prompts.
HUGE  tier (GPT-4o) when the assembled prompt exceeds 8 000 characters
(large artifacts have been loaded into context).

Artifact handles in *context* are resolved to their content before the prompt
is built, so the LLM always sees readable text, not opaque handles.
"""
from __future__ import annotations

import json

import artifact_store
import llm_gateway
from schemas import DecisionOutput, Goal, LLMTier, MemoryEntry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decide(
    goal: Goal,
    available_tools: list[dict],
    context: list[dict],
    memory_results: list[MemoryEntry],
) -> DecisionOutput:
    """
    Select the next action for *goal*.

    Parameters
    ----------
    goal            : The Goal being worked on (may carry an artifact_handle).
    available_tools : Tool descriptors from action.get_available_tools().
    context         : Accumulated step history for this goal (last N steps).
    memory_results  : Entries from memory.search() relevant to the query.
    """
    # ------------------------------------------------------------------
    # 1. Enrich context — resolve artifact handles to readable content
    # ------------------------------------------------------------------
    enriched_context: list[dict] = []
    for entry in context[-6:]:   # last 6 steps to keep prompt bounded
        enriched = dict(entry)
        result_str = str(entry.get("result", ""))
        if artifact_store.is_artifact_handle(result_str):
            handle = artifact_store.extract_handle(result_str)
            try:
                content = artifact_store.load(handle)
                excerpt = content[:4000]
                if len(content) > 4000:
                    excerpt += "\n… [truncated — full content in artifact store]"
                enriched["result"] = excerpt
                enriched["artifact_handle"] = handle
            except FileNotFoundError:
                pass
        enriched_context.append(enriched)

    # ------------------------------------------------------------------
    # 2. Load goal-level artifact if present
    # ------------------------------------------------------------------
    goal_artifact_block = ""
    if goal.artifact_handle:
        try:
            content = artifact_store.load(goal.artifact_handle)
            excerpt = content[:4000]
            if len(content) > 4000:
                excerpt += "\n… [truncated]"
            goal_artifact_block = (
                f"\n=== GOAL ARTIFACT ({goal.artifact_handle}) ===\n{excerpt}\n"
            )
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------
    # 3. Build prompt blocks
    # ------------------------------------------------------------------
    memory_block = ""
    if memory_results:
        memory_block = "=== MEMORY ===\n" + "\n".join(
            f"  [{e.kind}] {e.key}: {e.value[:300]}"
            for e in memory_results
        )

    context_block = (
        "=== RECENT STEPS ===\n" + json.dumps(enriched_context, indent=2)
        if enriched_context else ""
    )

    tools_block = "=== AVAILABLE TOOLS ===\n" + json.dumps(available_tools, indent=2)

    prompt = f"""You are the Decision module of an AI agent.

Goal ID   : {goal.id}
Goal      : {goal.description}
{goal_artifact_block}
{memory_block}

{context_block}

{tools_block}

=== INSTRUCTIONS ===
Choose EXACTLY ONE action:

1. kind="tool_call"
   — Use this when you need more information to answer the goal.
   — Specify tool_name (must be one of the tool names above) and arguments.
   — Do NOT repeat a tool call with identical arguments already present in recent steps.

2. kind="final_answer"
   — Use this when you have enough information (from memory, artifact, or steps) to answer.
   — Provide a complete, helpful, well-structured answer in the `answer` field.

Rules:
- Return ONLY ONE kind (never both).
- Arguments must be strings, numbers, or booleans — no nested objects.
- If a relevant artifact is shown above, use it to answer; don't re-fetch the same page.
- If memory already contains the answer, use it directly.

Respond with a DecisionOutput JSON."""

    # ------------------------------------------------------------------
    # 4. Route to appropriate tier
    # ------------------------------------------------------------------
    tier = LLMTier.HUGE if len(prompt) > 8_000 else LLMTier.LARGE
    result = llm_gateway.call_llm(prompt, DecisionOutput, tier)

    # ------------------------------------------------------------------
    # 5. Enforce mutual exclusivity (defensive)
    # ------------------------------------------------------------------
    if result.kind == "tool_call" and result.tool_call is None:
        result.kind   = "final_answer"
        result.answer = (
            result.answer
            or "I was unable to select an appropriate tool. Please rephrase your query."
        )
    elif result.kind == "final_answer" and not result.answer:
        result.answer = "I was unable to formulate a complete answer at this time."

    return result
