"""
agent6.py - Central orchestration loop for EAG V3 Session 6.

Architecture: Memory -> Perception -> Decision -> Action -> Artifact Store

Four target query scenarios
---------------------------
A) Claude Shannon Wikipedia  - large context via artifact store
B) Tokyo activities          - cross-goal memory (weather -> activities)
C) Mom's birthday (2 runs)   - durable memory across process restarts
D) Asyncio research          - multi-source synthesis with multiple artifacts
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# Force UTF-8 output on Windows so Unicode characters don't crash cp1252 consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from google import genai
from google.genai import types as genai_types
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import action
import artifact_store
import decision
import memory
import perception
from schemas import Goal, LLMTier

# ---------------------------------------------------------------------------
# Load environment
# ---------------------------------------------------------------------------

load_dotenv()

import os
_GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
_OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

if not _GEMINI_KEY:
    sys.exit("❌  GEMINI_API_KEY is not set.  Add it to your .env file.")
if not _OPENAI_KEY:
    sys.exit("❌  OPENAI_API_KEY is not set.  Add it to your .env file.")

_gemini_client = genai.Client(api_key=_GEMINI_KEY)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_STEPS_PER_GOAL  = 8   # inner Decision→Action iterations per goal
MAX_PERCEPTION_LOOPS = 4  # outer Perception verification loops

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   Agent6 ·  EAG V3 Session 6  ·  Modular Agentic Architecture ║
║   Memory · Perception · Decision · Action · Artifact Store   ║
╚══════════════════════════════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# Inner loop: run a single Goal to completion
# ---------------------------------------------------------------------------

async def _run_goal(
    goal: Goal,
    available_tools: list[dict],
    session: ClientSession,
    mem_results: list,
    global_history: list[dict],
) -> Goal:
    """
    Decision → Action inner loop for one Goal.

    Iterates up to MAX_STEPS_PER_GOAL times; stops early when Decision
    returns kind="final_answer".
    """
    local_context: list[dict] = list(global_history)

    print(f"\n  🎯  Goal [{goal.id}]: {goal.description}")

    for step in range(MAX_STEPS_PER_GOAL):
        # --- DECISION ---------------------------------------------------
        dec_out = decision.decide(goal, available_tools, local_context, mem_results)

        if dec_out.kind == "final_answer":
            goal.result = dec_out.answer
            goal.status = "done"
            print(f"  ✅  [{goal.id}] answered after {step} tool step(s).")
            return goal

        if dec_out.tool_call is None:
            goal.status = "failed"
            print(f"  ⚠️   [{goal.id}] Decision returned no valid action.")
            return goal

        # --- ACTION -----------------------------------------------------
        tc = dec_out.tool_call
        args_preview = json.dumps(tc.arguments)[:80]
        print(f"  🔧  [{goal.id}] step {step}: {tc.tool_name}({args_preview}…)")

        act_result = await action.execute_tool_call(tc, session)

        if not act_result.success:
            print(f"  ❌  Tool error: {act_result.error}")
            step_record: dict = {
                "step":             step,
                "goal_id":          goal.id,
                "goal_description": goal.description,
                "tool":             tc.tool_name,
                "args":             tc.arguments,
                "result":           f"Error: {act_result.error}",
                "success":          False,
            }
        else:
            if act_result.artifact_handle:
                goal.artifact_handle = act_result.artifact_handle
                print(f"  📦  Large result → artifact [{act_result.artifact_handle}]")
            else:
                preview = act_result.result[:120].replace("\n", " ")
                print(f"  📄  Result: {preview}…")

            step_record = {
                "step":             step,
                "goal_id":          goal.id,
                "goal_description": goal.description,
                "tool":             tc.tool_name,
                "args":             tc.arguments,
                "result":           act_result.result,
                "artifact_handle":  act_result.artifact_handle,
                "success":          True,
            }

            # Persist tool outcome to memory (truncated)
            memory.write_direct(
                key=f"{goal.id}_step{step}_{tc.tool_name}",
                value=act_result.result[:600],
                kind="tool_outcome",
                tags=[tc.tool_name, goal.id],
            )

        local_context.append(step_record)
        global_history.append(step_record)

    # Exhausted steps without a final answer
    goal.status = "failed"
    print(f"  ⚠️   [{goal.id}] hit max steps ({MAX_STEPS_PER_GOAL}) without resolution.")
    return goal


# ---------------------------------------------------------------------------
# Synthesis helper
# ---------------------------------------------------------------------------

def _synthesise(query: str, goals: list[Goal]) -> str:
    """
    Merge multiple completed goals into a single coherent answer.
    Routes through Groq → gemini-1.5-flash-8b to avoid gemini-2.0-flash quota limits.
    """
    from openai import OpenAI

    done   = [g for g in goals if g.status == "done" and g.result]
    failed = [g for g in goals if g.status == "failed"]

    if not done:
        return "I was unable to complete your request. Please try rephrasing."

    if len(done) == 1 and not failed:
        return done[0].result  # type: ignore[return-value]

    # Build synthesis prompt
    parts = [f"Original query: {query}\n"]
    for g in done:
        excerpt = (g.result or "")[:1500]
        parts.append(f"[{g.id}] {g.description}:\n{excerpt}")
    if failed:
        parts.append(
            "Note: the following sub-goals could not be completed: "
            + ", ".join(g.description for g in failed)
        )
    parts.append(
        "\nUsing the above information, write a comprehensive, well-structured "
        "final answer that addresses the original query."
    )
    prompt = "\n\n".join(parts)

    # ── 1st: Groq (fast, generous free tier) ─────────────────────────────────
    try:
        _groq = OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
        resp = _groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"  [fallback] Groq synthesis failed ({e}), trying gemini-1.5-flash-8b…")

    # ── 2nd: gemini-1.5-flash-8b (separate free quota bucket) ────────────────
    response = _gemini_client.models.generate_content(
        model="gemini-1.5-flash-8b",
        contents=prompt,
        config=genai_types.GenerateContentConfig(temperature=0.2),
    )
    return response.text


# ---------------------------------------------------------------------------
# Main query processor
# ---------------------------------------------------------------------------

async def process_query(
    query: str,
    session: ClientSession,
    available_tools: list[dict],
) -> str:
    """
    Full pipeline for one user query.

    1. Search memory.
    2. Perception → decompose into Goals.
    3. Outer loop: for each pending Goal run the Decision→Action inner loop,
       then re-run Perception to verify statuses.
    4. Synthesise final answer.
    5. Persist key facts back to memory.
    """
    divider = "═" * 62
    print(f"\n{divider}")
    print(f"  📥  Query: {query}")
    print(divider)

    # --- Memory search -----------------------------------------------
    mem_results = memory.search(query)
    if mem_results:
        print(f"\n  🧠  Memory: {len(mem_results)} relevant entries found")
        for m in mem_results:
            print(f"       [{m.kind}] {m.key}: {m.value[:90]}")

    # --- Initial perception ------------------------------------------
    print("\n  👁   Perception: decomposing query…")
    perc_out = perception.perceive(query, mem_results, [], existing_goals=None)

    print(f"       → {len(perc_out.goals)} goal(s):")
    for g in perc_out.goals:
        artifact_hint = " [artifact]" if g.needs_artifact else ""
        print(f"         • [{g.id}]{artifact_hint} {g.description}")

    global_history: list[dict] = []

    # --- Outer loop --------------------------------------------------
    for loop_num in range(MAX_PERCEPTION_LOOPS):
        pending = [g for g in perc_out.goals if g.status == "pending"]
        if not pending:
            print(f"\n  ✨  All goals completed (loop {loop_num}).")
            break

        print(f"\n  🔄  Loop {loop_num + 1}: {len(pending)} goal(s) pending")

        for goal in pending:
            # Mark in-progress in the shared list
            for i, g in enumerate(perc_out.goals):
                if g.id == goal.id:
                    perc_out.goals[i].status = "in_progress"

            updated = await _run_goal(
                goal, available_tools, session, mem_results, global_history
            )

            # Write updated goal back into the perception output
            for i, g in enumerate(perc_out.goals):
                if g.id == updated.id:
                    perc_out.goals[i] = updated

        # --- Verification pass (Perception as Verifier) --------------
        if loop_num < MAX_PERCEPTION_LOOPS - 1:
            still_pending = [g for g in perc_out.goals if g.status == "pending"]
            if still_pending:
                print("\n  👁   Perception: verifying goal statuses…")
                perc_out = perception.perceive(
                    query, mem_results, global_history,
                    existing_goals=perc_out.goals,
                )

    # --- Synthesise --------------------------------------------------
    print("\n  🔮  Synthesising final answer…")
    final_answer = _synthesise(query, perc_out.goals)

    # --- Persist important facts -------------------------------------
    _maybe_persist(query, final_answer)

    return final_answer


def _maybe_persist(query: str, answer: str) -> None:
    """
    Heuristically decide whether this interaction contains a fact worth keeping.
    Saves to memory so future runs can use it (e.g. mom's birthday).
    """
    persist_keywords = [
        "remember", "my name is", "i am", "birthday", "prefer",
        "always", "never", "favorite", "favourite", "note that",
        "don't forget", "keep in mind",
    ]
    q_lower = query.lower()
    if any(kw in q_lower for kw in persist_keywords):
        memory.write(
            value=f"User said: {query}",
            key=None,   # let the LLM pick a key
        )


# ---------------------------------------------------------------------------
# REPL helpers
# ---------------------------------------------------------------------------

def _show_memory() -> None:
    entries = memory.get_all()
    if not entries:
        print("  (no memory entries yet)")
        return
    print(f"\n  📚  Memory — {len(entries)} entries:")
    for e in entries:
        print(f"    [{e.kind}] {e.key}: {e.value[:100]}")
    print()


def _show_artifacts() -> None:
    arts = artifact_store.list_all()
    if not arts:
        print("  (no artifacts yet)")
        return
    print(f"\n  📦  Artifacts — {len(arts)} files:")
    for a in arts:
        print(f"    {a['handle']}  ({a['size_bytes']:,} bytes)")
    print()


HELP_TEXT = """
Commands:
  <any text>    → process as a query
  memory        → show all stored memory entries
  artifacts     → list saved artifact files
  help          → show this message
  exit / quit   → exit
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    print(BANNER)

    # Build MCP server parameters (server runs as a subprocess)
    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
        cwd=str(Path(__file__).parent),
    )

    print("  🚀  Starting MCP server…", flush=True)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            available_tools = await action.get_available_tools(session)
            tool_names = [t["name"] for t in available_tools]
            print(f"  🔧  Tools available: {tool_names}")
            print(HELP_TEXT)

            while True:
                try:
                    raw = input("🤔  Query › ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n  Goodbye!")
                    break

                if not raw:
                    continue
                if raw.lower() in ("exit", "quit"):
                    print("  Goodbye!")
                    break
                if raw.lower() == "memory":
                    _show_memory()
                    continue
                if raw.lower() == "artifacts":
                    _show_artifacts()
                    continue
                if raw.lower() in ("help", "?"):
                    print(HELP_TEXT)
                    continue

                try:
                    answer = await process_query(raw, session, available_tools)
                    print(f"\n{'═'*62}")
                    print("  📤  Answer:")
                    print(f"{'═'*62}")
                    print(answer)
                    print()
                except Exception as exc:
                    print(f"\n  ❌  Error: {exc}")
                    import traceback
                    traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
