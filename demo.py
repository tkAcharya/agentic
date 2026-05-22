"""
demo.py — YouTube Demo: EAG V3 Agent6
         Modular Agentic Architecture with 3-Tier LLM Fallback Chain

         Runs two preset queries automatically — no user input needed.
         Designed for a 30–60 second screen-recording demo.

Usage:
    python demo.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

# ── Windows: enable ANSI + UTF-8 ────────────────────────────────────────────
os.system("")  # enables ANSI escape codes in Windows conhost / PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Load env before importing any modules ────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import action
import artifact_store
import decision
import memory
import perception
from schemas import Goal, LLMTier

# ── ANSI colour palette ───────────────────────────────────────────────────────
CY  = "\033[96m"    # Cyan      — section headers
GR  = "\033[92m"    # Green     — success / answer
YL  = "\033[93m"    # Yellow    — fallback warnings
RD  = "\033[91m"    # Red       — errors
MG  = "\033[95m"    # Magenta   — tool calls
BL  = "\033[94m"    # Blue      — memory / info
WH  = "\033[97m"    # White     — body text
BO  = "\033[1m"     # Bold
DI  = "\033[2m"     # Dim
RE  = "\033[0m"     # Reset

# ── Demo configuration ────────────────────────────────────────────────────────
PAUSE_AFTER_HEADER   = 2.0   # seconds
PAUSE_BETWEEN_STEPS  = 0.4
PAUSE_BEFORE_ANSWER  = 0.8
PAUSE_BETWEEN_QUERIES = 2.0

DEMO_QUERIES = [
    "What is the square root of 256 multiplied by 3?",
    "Who was Claude Shannon and what is he famous for?",
]

MAX_STEPS_PER_GOAL  = 8
MAX_PERCEPTION_LOOPS = 3


# ── Pretty-print helpers ──────────────────────────────────────────────────────
def p(msg: str = ""):
    print(msg, flush=True)

def banner():
    p(f"""
{CY}{BO}╔══════════════════════════════════════════════════════════════╗
║          EAG V3 · Session 6 · Agent6 Architecture Demo        ║
║      Memory · Perception · Decision · Action · Artifacts       ║
╚══════════════════════════════════════════════════════════════╝{RE}
""")

def show_architecture():
    p(f"{CY}{BO}  📐  Architecture Overview{RE}")
    p(f"{DI}  {'─'*58}{RE}")
    p(f"  {WH}User Query{RE}")
    p(f"       ↓")
    p(f"  {BL}{BO}[Memory]{RE}        {DI}← Recalls relevant past facts{RE}")
    p(f"       ↓")
    p(f"  {CY}{BO}[Perception]{RE}    {DI}← Decomposes query into atomic Goals{RE}")
    p(f"       ↓")
    p(f"  {MG}{BO}[Decision]{RE}      {DI}← Selects: tool_call OR final_answer{RE}")
    p(f"       ↓")
    p(f"  {YL}{BO}[Action]{RE}        {DI}← Executes MCP tools (web/wiki/calc){RE}")
    p(f"       ↓")
    p(f"  {GR}{BO}[Answer]{RE}        {DI}← Synthesised final response{RE}")
    p()

def show_fallback_chain():
    p(f"{CY}{BO}  🔗  LLM Fallback Chain  (TINY / LARGE tier){RE}")
    p(f"{DI}  {'─'*58}{RE}")
    p(f"  {WH}1st{RE}  {GR}●  gemini-2.0-flash{RE}     {DI}← primary{RE}")
    p(f"         {DI}│  (quota exhausted? → immediate switch, no waiting){RE}")
    p(f"  {WH}2nd{RE}  {YL}●  Groq llama-3.3-70b{RE}  {DI}← first fallback{RE}")
    p(f"         {DI}│  (quota exhausted? → switch again){RE}")
    p(f"  {WH}3rd{RE}  {MG}●  gemini-1.5-flash-8b{RE} {DI}← final fallback (own quota bucket){RE}")
    p()

def show_tools(tool_names: list[str]):
    p(f"{CY}{BO}  🔧  MCP Tools Registered{RE}")
    p(f"{DI}  {'─'*58}{RE}")
    for t in tool_names:
        icon = {"web_search": "🌐", "wikipedia_fetch": "📖", "calculator": "🧮"}.get(t, "🔧")
        p(f"       {icon}  {WH}{t}{RE}")
    p()

def divider(label: str = ""):
    if label:
        pad = (58 - len(label) - 2) // 2
        p(f"\n{CY}{'═'*pad}  {BO}{label}{RE}{CY}{'═'*pad}{RE}")
    else:
        p(f"\n{CY}{'═'*62}{RE}")

def info(icon: str, msg: str, color: str = WH):
    p(f"  {icon}  {color}{msg}{RE}")

def warn(msg: str):
    p(f"  {YL}⚡  {msg}{RE}")

def success(msg: str):
    p(f"  {GR}✅  {msg}{RE}")

def tool_call(name: str, args_preview: str):
    p(f"  {MG}🔧  {BO}{name}{RE}{MG}({args_preview}){RE}")

def answer_box(query: str, answer: str):
    p(f"\n{GR}{BO}{'═'*62}")
    p(f"  📤  ANSWER")
    p(f"{'═'*62}{RE}")
    p(f"  {DI}Query:{RE} {WH}{query}{RE}")
    p(f"\n  {GR}{BO}{answer.strip()}{RE}")
    p(f"{GR}{BO}{'═'*62}{RE}\n")


# ── Core logic (mirrors agent6.py with coloured output) ──────────────────────

async def _run_goal(
    goal: Goal,
    available_tools: list[dict],
    session: ClientSession,
    mem_results: list,
    global_history: list[dict],
) -> Goal:
    local_context: list[dict] = list(global_history)
    info("🎯", f"Goal [{goal.id}]: {goal.description}", CY)

    for step in range(MAX_STEPS_PER_GOAL):
        dec_out = decision.decide(goal, available_tools, local_context, mem_results)

        if dec_out.kind == "final_answer":
            goal.result = dec_out.answer
            goal.status = "done"
            success(f"[{goal.id}] answered after {step} tool step(s).")
            return goal

        if dec_out.tool_call is None:
            goal.status = "failed"
            warn(f"[{goal.id}] No valid action returned.")
            return goal

        tc = dec_out.tool_call
        args_preview = json.dumps(tc.arguments)[:60]
        time.sleep(PAUSE_BETWEEN_STEPS)
        tool_call(tc.tool_name, args_preview + "…")

        act_result = await action.execute_tool_call(tc, session)

        if not act_result.success:
            p(f"  {RD}❌  Tool error: {act_result.error}{RE}")
            step_record: dict = {
                "step": step, "goal_id": goal.id, "goal_description": goal.description,
                "tool": tc.tool_name, "args": tc.arguments,
                "result": f"Error: {act_result.error}", "success": False,
            }
        else:
            if act_result.artifact_handle:
                goal.artifact_handle = act_result.artifact_handle
                info("📦", f"Large result saved → artifact [{act_result.artifact_handle}]", BL)
            else:
                preview = act_result.result[:100].replace("\n", " ")
                info("📄", f"Result: {preview}…", DI)

            step_record = {
                "step": step, "goal_id": goal.id, "goal_description": goal.description,
                "tool": tc.tool_name, "args": tc.arguments,
                "result": act_result.result,
                "artifact_handle": act_result.artifact_handle,
                "success": True,
            }
            memory.write_direct(
                key=f"{goal.id}_step{step}_{tc.tool_name}",
                value=act_result.result[:600],
                kind="tool_outcome",
                tags=[tc.tool_name, goal.id],
            )

        local_context.append(step_record)
        global_history.append(step_record)

    goal.status = "failed"
    warn(f"[{goal.id}] Hit max steps without resolution.")
    return goal


def _synthesise_answer(query: str, goals: list[Goal]) -> str:
    """
    Merge multiple completed goals into one coherent answer.
    Routes through Groq → gemini-1.5-flash-8b fallback chain
    so it never hits a dead-end on exhausted Gemini quota.
    """
    from openai import OpenAI

    done   = [g for g in goals if g.status == "done" and g.result]
    failed = [g for g in goals if g.status == "failed"]

    if not done:
        return "Unable to complete your request."
    if len(done) == 1 and not failed:
        return done[0].result  # type: ignore[return-value]

    # Build synthesis prompt
    parts = [f"Original query: {query}\n"]
    for g in done:
        parts.append(f"[{g.id}] {g.description}:\n{(g.result or '')[:1500]}")
    if failed:
        parts.append(
            "Note: the following sub-goals could not be completed: "
            + ", ".join(g.description for g in failed)
        )
    parts.append(
        "\nUsing the above information, write a comprehensive, "
        "well-structured final answer that addresses the original query."
    )
    prompt = "\n\n".join(parts)

    # ── 1st: Groq (fast, generous free tier) ─────────────────────────────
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
        info("⚡", f"Synthesis fallback: Groq failed ({e}), trying gemini-1.5-flash-8b…", YL)

    # ── 2nd: gemini-1.5-flash-8b (separate free quota bucket) ────────────
    from google import genai
    from google.genai import types as genai_types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model="gemini-1.5-flash-8b",
        contents=prompt,
        config=genai_types.GenerateContentConfig(temperature=0.2),
    )
    return resp.text


async def run_demo_query(
    query: str,
    session: ClientSession,
    available_tools: list[dict],
) -> None:
    divider(f"QUERY {DEMO_QUERIES.index(query) + 1}")
    info("📥", f'"{query}"', WH)
    p()

    mem_results = memory.search(query)
    if mem_results:
        info("🧠", f"Memory: {len(mem_results)} relevant entries recalled", BL)

    info("👁 ", "Perception: decomposing query into goals…", CY)
    time.sleep(PAUSE_BETWEEN_STEPS)
    perc_out = perception.perceive(query, mem_results, [], existing_goals=None)

    p(f"       {DI}→ {len(perc_out.goals)} goal(s) identified:{RE}")
    for g in perc_out.goals:
        hint = " [artifact]" if g.needs_artifact else ""
        p(f"         {CY}•{RE} [{g.id}]{hint} {g.description}")

    global_history: list[dict] = []

    for loop_num in range(MAX_PERCEPTION_LOOPS):
        pending = [g for g in perc_out.goals if g.status == "pending"]
        if not pending:
            p(f"\n  {GR}✨  All goals completed (loop {loop_num}).{RE}")
            break

        p(f"\n  {WH}🔄  Loop {loop_num + 1}: {len(pending)} goal(s) pending{RE}")

        for goal in pending:
            for i, g in enumerate(perc_out.goals):
                if g.id == goal.id:
                    perc_out.goals[i].status = "in_progress"

            updated = await _run_goal(
                goal, available_tools, session, mem_results, global_history
            )
            for i, g in enumerate(perc_out.goals):
                if g.id == updated.id:
                    perc_out.goals[i] = updated

        if loop_num < MAX_PERCEPTION_LOOPS - 1:
            still_pending = [g for g in perc_out.goals if g.status == "pending"]
            if still_pending:
                info("👁 ", "Perception: verifying goal statuses…", CY)
                perc_out = perception.perceive(
                    query, mem_results, global_history,
                    existing_goals=perc_out.goals,
                )

    info("🔮", "Synthesising final answer…", MG)
    time.sleep(PAUSE_BEFORE_ANSWER)
    final = _synthesise_answer(query, perc_out.goals)

    answer_box(query, final)


# ── Entry point ───────────────────────────────────────────────────────────────

async def main() -> None:
    banner()
    time.sleep(PAUSE_AFTER_HEADER)

    show_architecture()
    time.sleep(PAUSE_AFTER_HEADER)

    show_fallback_chain()
    time.sleep(PAUSE_AFTER_HEADER)

    server_params = StdioServerParameters(
        command="python",
        args=["mcp_server.py"],
        cwd=str(Path(__file__).parent),
    )

    info("🚀", "Starting MCP server…", WH)

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            available_tools = await action.get_available_tools(session)
            tool_names = [t["name"] for t in available_tools]
            show_tools(tool_names)
            time.sleep(PAUSE_AFTER_HEADER)

            for query in DEMO_QUERIES:
                await run_demo_query(query, session, available_tools)
                time.sleep(PAUSE_BETWEEN_QUERIES)

    divider()
    p(f"\n  {GR}{BO}🎬  Demo complete!{RE}")
    p(f"  {DI}Fallback chain: gemini-2.0-flash → Groq llama-3.3-70b → gemini-1.5-flash-8b{RE}\n")


if __name__ == "__main__":
    asyncio.run(main())
