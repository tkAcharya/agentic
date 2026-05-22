"""
action.py — Pure Python MCP dispatcher. Zero LLM calls.

Responsibilities
----------------
1. List available MCP tools for Decision to reason about.
2. Execute a ToolCall via the live MCP ClientSession.
3. Strip internal artifact handles before forwarding arguments to external tools.
4. Save large results (> 4 KB) to the Artifact Store and return a handle reference.
"""
from __future__ import annotations

import json

from mcp import ClientSession

import artifact_store
from schemas import ActionResult, ToolCall

# Results larger than this are saved to the artifact store instead of being
# returned inline, keeping context windows small.
LARGE_THRESHOLD_BYTES = 4096  # 4 KB


# ---------------------------------------------------------------------------
# Tool listing
# ---------------------------------------------------------------------------

async def get_available_tools(session: ClientSession) -> list[dict]:
    """
    Return a JSON-serialisable list of tool descriptors from the MCP server.
    Decision uses this to know which tools it can invoke.
    """
    tools_result = await session.list_tools()
    return [
        {
            "name":         tool.name,
            "description":  tool.description or "",
            "input_schema": tool.inputSchema or {},
        }
        for tool in tools_result.tools
    ]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

async def execute_tool_call(
    tool_call: ToolCall,
    session: ClientSession,
) -> ActionResult:
    """
    Execute *tool_call* via *session*.

    Key rules
    ---------
    * Artifact handles in arguments are resolved to their content BEFORE the
      call (truncated to 2 000 chars so we don't flood the external tool).
    * Results > 4 KB are written to the Artifact Store; the returned
      ActionResult.result is then "[artifact:HANDLE]".
    """
    # ------------------------------------------------------------------
    # 1. Sanitise arguments — resolve / strip artifact handles
    # ------------------------------------------------------------------
    clean_args: dict = {}
    for key, val in tool_call.arguments.items():
        if isinstance(val, str) and artifact_store.is_artifact_handle(val):
            handle = artifact_store.extract_handle(val)
            try:
                content = artifact_store.load(handle)
                # Truncate — we pass a relevant excerpt, not the full blob
                clean_args[key] = content[:2000]
            except FileNotFoundError:
                clean_args[key] = val  # pass through if somehow missing
        else:
            clean_args[key] = val

    # ------------------------------------------------------------------
    # 2. Execute via MCP session
    # ------------------------------------------------------------------
    try:
        result = await session.call_tool(tool_call.tool_name, clean_args)
    except Exception as exc:
        return ActionResult(
            success=False,
            result="",
            tool_name=tool_call.tool_name,
            error=str(exc),
        )

    # ------------------------------------------------------------------
    # 3. Extract text content
    # ------------------------------------------------------------------
    content_parts: list[str] = []
    for item in result.content:
        if hasattr(item, "text") and item.text:
            content_parts.append(item.text)

    content = "\n".join(content_parts)

    # ------------------------------------------------------------------
    # 4. Large-payload handling → Artifact Store
    # ------------------------------------------------------------------
    if len(content.encode("utf-8")) > LARGE_THRESHOLD_BYTES:
        handle = artifact_store.save(content)
        return ActionResult(
            success=True,
            result=artifact_store.make_handle_ref(handle),
            artifact_handle=handle,
            tool_name=tool_call.tool_name,
        )

    return ActionResult(
        success=True,
        result=content,
        tool_name=tool_call.tool_name,
    )
