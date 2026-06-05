# AI Research Assistant

A Streamlit chat app backed by a LangGraph ReAct agent (Claude Opus 4.8) that
researches topics with web search and saves findings to files via MCP tools.

## Architecture

```
app.py (Streamlit UI)
   -> src/agent.py        AIAgent + persistent MCP connection manager
        -> src/mcp_server.py     custom filesystem MCP server (sandboxed)
        -> Tavily MCP            hosted web search over Streamable HTTP
   -> src/injection_detector.py  screens untrusted tool output
```

## Setup

```bash
python -m venv mcp_env && source mcp_env/bin/activate
pip install -r requirements.txt
```

Create `src/.env`:

```
ANTHROPIC_API_KEY=your-key
TAVILY_API_KEY=your-key   # optional; without it, only filesystem tools load
```

Run:

```bash
streamlit run app.py
```

## Production features

- Filesystem sandbox — all file tools are confined to a workspace dir, blocking
  path traversal and secret exfiltration (`src/mcp_server.py`).
- Prompt-injection detection — heuristic (plus optional Claude) screening of user
  input; tool-output screening is implemented but currently off (`src/injection_detector.py`).
- Persistent MCP connections — sessions are opened once on a background event
  loop and reused across turns, instead of re-spawning per message (`src/agent.py`).
- Hosted Tavily over Streamable HTTP — web search with no Node/subprocess
  dependency.
- Bounded agent loop — a per-turn recursion limit stops a runaway ReAct loop from
  hanging the app.

## Future work

- Tool-output screening — re-enable injection screening on tool results once
  tuned to avoid false positives on legitimate web content.
- Durable memory — persist conversation state and trim history to bound cost.
- Streaming — stream tokens to the UI instead of one blocking reply.
- Resilience — retry/backoff on rate limits and transient API errors.
- Prompt caching — cache the system prompt to cut input cost.
- Approval gate — human confirmation before destructive file writes.
- Observability — tracing for latency, tokens, and tool calls.
- Multi-tenancy — per-user auth and isolated workspaces.
- Deployment — Dockerfile and healthcheck.
