"""
perception.py — Goal decomposition and verification. Pinned to Gemini (LARGE tier).

Two modes of operation
----------------------
Initial call  : decompose the raw user query into a list[Goal].
Subsequent    : re-evaluate *existing_goals* against *history* and update statuses
                (this is the "Verifier" role described in the course).

The module never executes tools or touches the Artifact Store directly — it
only references artifact handles that may appear in *history*.
"""
from __future__ import annotations

from typing import Optional

import llm_gateway
from schemas import Goal, LLMTier, MemoryEntry, PerceptionOutput


def perceive(
    query: str,
    memory_results: list[MemoryEntry],
    history: list[dict],
    existing_goals: Optional[list[Goal]] = None,
) -> PerceptionOutput:
    """
    Decompose *query* into goals, or verify / update *existing_goals*.

    Parameters
    ----------
    query          : The original user query (kept stable across loops).
    memory_results : Entries returned by memory.search() for context.
    history        : List of step dicts accumulated by the action loop.
    existing_goals : If provided, Perception updates their statuses instead of
                     creating a fresh decomposition.

    Returns
    -------
    PerceptionOutput with an up-to-date list[Goal] and relevant_memory_keys.
    """
    # ------------------------------------------------------------------
    # Build context blocks
    # ------------------------------------------------------------------
    memory_block = ""
    if memory_results:
        memory_block = "=== RELEVANT MEMORY ===\n" + "\n".join(
            f"  [{e.kind}] {e.key}: {e.value[:250]}"
            for e in memory_results
        )

    history_block = ""
    if history:
        lines = []
        for i, h in enumerate(history[-10:]):   # cap at last 10 steps
            tool    = h.get("tool", "N/A")
            goal_d  = h.get("goal_description", "N/A")[:80]
            result  = str(h.get("result", ""))[:200]
            success = "✓" if h.get("success", True) else "✗"
            lines.append(f"  [{success}] Step {i}: tool={tool} | goal={goal_d} | result={result}")
        history_block = "=== CONVERSATION HISTORY ===\n" + "\n".join(lines)

    existing_block = ""
    if existing_goals:
        lines = [
            f"  [{g.status}] {g.id}: {g.description}"
            f" | result={str(g.result)[:120] if g.result else 'None'}"
            f" | artifact={g.artifact_handle or 'None'}"
            for g in existing_goals
        ]
        existing_block = "=== EXISTING GOALS (update statuses) ===\n" + "\n".join(lines)

    mode_instruction = (
        "UPDATE the status of each existing goal based on the conversation history above.\n"
        "Preserve each goal's id exactly. Mark a goal 'done' only if history shows its "
        "result was obtained. Keep 'pending' if not yet attempted. Mark 'failed' only "
        "if there was a clear error and no retry is sensible."
        if existing_goals else
        "DECOMPOSE the user query into 1–4 distinct, atomic, bounded goals.\n"
        "Assign sequential IDs: goal_1, goal_2, … \n"
        "Set needs_artifact=true for any goal whose result will likely exceed 4 KB "
        "(e.g. fetching a full Wikipedia article or large document)."
    )

    prompt = f"""You are the Perception module of an AI agent.

User Query: {query}

{memory_block}

{history_block}

{existing_block}

=== INSTRUCTIONS ===
{mode_instruction}

Additional rules:
- Each goal must be independently executable.
- relevant_memory_keys: list the keys from memory that are most useful for these goals.
- reasoning: briefly explain your decomposition or status-update decisions.

Respond with a PerceptionOutput JSON."""

    result = llm_gateway.call_llm(prompt, PerceptionOutput, LLMTier.LARGE)

    # ------------------------------------------------------------------
    # When updating existing goals: preserve accumulated results / handles
    # that the LLM might have dropped from its output.
    # ------------------------------------------------------------------
    if existing_goals:
        old_map = {g.id: g for g in existing_goals}
        for i, new_g in enumerate(result.goals):
            old = old_map.get(new_g.id)
            if old:
                if old.result and not new_g.result:
                    result.goals[i].result = old.result
                if old.artifact_handle and not new_g.artifact_handle:
                    result.goals[i].artifact_handle = old.artifact_handle

    return result
