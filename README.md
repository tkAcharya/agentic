# 🤖 Agent6 — Modular Agentic Architecture

> **EAG V3 · Session 6** — A production-grade AI agent built on a clean **Memory → Perception → Decision → Action → Artifact Store** pipeline, powered by a 3-tier LLM fallback chain.

---

## ✨ Features

- **Modular pipeline** — each cognitive stage is an independent, replaceable module
- **3-tier LLM fallback chain** — never hits a dead-end on quota limits
  - 🥇 `gemini-2.0-flash` (primary)
  - 🥈 `Groq llama-3.3-70b-versatile` (first fallback)
  - 🥉 `gemini-1.5-flash-8b` (final fallback, separate quota bucket)
- **MCP tool integration** — tools exposed over the Model Context Protocol via stdio transport
- **Persistent memory** — key facts survive across process restarts (JSON-backed store)
- **Artifact store** — large results (e.g. full Wikipedia articles) are offloaded to disk and referenced by handle, keeping LLM context windows clean
- **Pydantic v2 contracts** — every inter-module message is fully validated; no raw dicts

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────┐    Recalls relevant past facts
│ Memory  │◄─────────────────────────────────
└─────────┘
    │
    ▼
┌────────────┐  Decomposes query into atomic Goals
│ Perception │
└────────────┘
    │
    ▼
┌──────────┐   Selects: tool_call OR final_answer
│ Decision │
└──────────┘
    │
    ▼
┌────────┐     Executes MCP tools (web / wiki / calc)
│ Action │
└────────┘
    │
    ▼
┌────────────────┐
│ Artifact Store │  Large results → disk, referenced by handle
└────────────────┘
    │
    ▼
 Synthesised Final Answer
```

The **outer loop** runs up to 4 Perception verification passes; the **inner loop** runs up to 8 Decision→Action steps per goal — giving the agent strong recovery capabilities without runaway execution.

---

## 🔧 MCP Tools (via `mcp_server.py`)

| Tool | Description |
|------|-------------|
| `web_search` | DuckDuckGo full-text search — no API key required |
| `wikipedia_fetch` | Full Wikipedia article (summary + content) |
| `calculator` | Safe AST-based math evaluator — no `eval()` |

The MCP server runs as a subprocess and communicates over stdio transport.

---

## 📁 Project Structure

```
agentic/
├── agent6.py          # Main orchestration loop (interactive REPL)
├── demo.py            # Auto-runs preset queries for screen-recording demos
├── perception.py      # Decomposes queries into atomic Goals
├── decision.py        # Selects next tool call or produces final answer
├── action.py          # Executes MCP tool calls, manages artifact offloading
├── memory.py          # Persistent key-value memory (JSON-backed)
├── artifact_store.py  # Disk-based artifact storage and retrieval
├── mcp_server.py      # FastMCP server: web_search, wikipedia_fetch, calculator
├── schemas.py         # Pydantic v2 data contracts for all modules
├── make_video.py      # Utility to render a demo screen recording
├── requirements.txt   # Python dependencies
├── state/
│   └── memory.json    # Persisted memory entries (auto-created)
└── artifacts/         # Stored large-result files (auto-created)
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+
- API keys for Gemini, Groq (see below)

### 2. Clone & set up environment

```bash
git clone https://github.com/tkAcharya/agentic.git
cd agentic

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure API keys

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_groq_api_key_here   # Groq uses the OpenAI-compatible SDK
GROQ_API_KEY=your_groq_api_key_here
```

> **Note**: Get a free Gemini key at [aistudio.google.com](https://aistudio.google.com) and a free Groq key at [console.groq.com](https://console.groq.com).

### 4. Run the interactive agent

```bash
python agent6.py
```

Available REPL commands:

| Command | Action |
|---------|--------|
| `<any text>` | Process as a query |
| `memory` | Show all stored memory entries |
| `artifacts` | List saved artifact files |
| `help` | Show help |
| `exit` / `quit` | Exit |

### 5. Run the demo (no user input needed)

```bash
python demo.py
```

Automatically runs two preset queries with coloured, annotated output — great for screen recordings.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `google-generativeai` | Gemini LLM client |
| `openai` | Groq API (OpenAI-compatible) |
| `mcp` | Model Context Protocol client + server |
| `duckduckgo-search` | Web search (no API key) |
| `wikipedia` | Wikipedia article fetching |
| `python-dotenv` | `.env` file loading |
| `pydantic` | Data validation and schemas |
| `httpx` | Async HTTP client |

---

## 🧠 Memory System

Memory persists to `state/memory.json` across restarts. Entries are classified into:

- `fact` — general world knowledge
- `preference` — user preferences
- `tool_outcome` — results of tool calls
- `scratchpad` — temporary working notes

Queries containing keywords like *"remember"*, *"birthday"*, *"prefer"*, etc. are automatically persisted for future sessions.

---

## 🎬 Demo

https://github.com/tkAcharya/agentic/blob/master/agent6_demo.mp4

---

## 📄 License

MIT
