import os
import atexit
import asyncio
import threading
from typing import List
from pathlib import Path
from functools import partial
from contextlib import AsyncExitStack

from langchain_anthropic import ChatAnthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from langgraph.errors import GraphRecursionError
from dotenv import load_dotenv
from injection_detector import PromptInjectionDetector

load_dotenv()

# Max agent super-steps per turn. Bounds the ReAct loop (search -> save ->
# summarize needs only a handful) so a misbehaving loop can't hang the UI.
RECURSION_LIMIT = 15


async def _connect_stdio(stack: AsyncExitStack, params: StdioServerParameters) -> ClientSession:
    """Open a local stdio MCP server (spawns a subprocess) and return its session."""
    read, write = await stack.enter_async_context(stdio_client(params))
    return await stack.enter_async_context(ClientSession(read, write))


async def _connect_http(stack: AsyncExitStack, url: str, headers: dict | None = None) -> ClientSession:
    """Open a remote MCP server over Streamable HTTP (no subprocess) and return its session."""
    # streamablehttp_client yields a 3-tuple (read, write, get_session_id).
    read, write, _ = await stack.enter_async_context(streamablehttp_client(url, headers=headers))
    return await stack.enter_async_context(ClientSession(read, write))


def _screen_tools(tools, detector):
    """Wrap each tool so its output is screened for prompt injection before it
    re-enters the model's context."""
    screened = []
    for tool in tools:
        if getattr(tool, "coroutine", None) is not None:
            orig = tool.coroutine

            async def _wrapped(*args, _orig=orig, _name=tool.name, **kwargs):
                out = await _orig(*args, **kwargs)
                return detector.screen_output(str(out), source=_name)

            screened.append(tool.model_copy(update={"coroutine": _wrapped}))
        elif getattr(tool, "func", None) is not None:
            orig = tool.func

            def _wrapped(*args, _orig=orig, _name=tool.name, **kwargs):
                out = _orig(*args, **kwargs)
                return detector.screen_output(str(out), source=_name)

            screened.append(tool.model_copy(update={"func": _wrapped}))
        else:
            screened.append(tool)
    return screened


class MCPConnectionManager:
    """Holds MCP stdio sessions open for the lifetime of the app.

    MCP's stdio_client / ClientSession are anyio-based async context managers:
    they must be entered, used, and torn down on the *same* event loop. So we
    run one dedicated event loop in a background thread, open every session once
    inside it, and submit agent invocations onto that loop from Streamlit's
    thread via run_coroutine_threadsafe.
    """

    def __init__(self):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._exit_stack: AsyncExitStack | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._setup_error: Exception | None = None
        self.tools: list = []

    # --- lifecycle ----------------------------------------------------------
    def start(self, servers: list[tuple[str, object]]):
        """Spawn the background loop and open all sessions. Blocks until ready.

        `servers` is a list of (name, connector) where connector is an async
        callable taking an AsyncExitStack and returning an initialized-ready
        ClientSession (see _connect_stdio / _connect_http).
        """
        self._thread = threading.Thread(
            target=self._run, args=(servers,), daemon=True, name="mcp-loop"
        )
        self._thread.start()
        self._ready.wait()
        if self._setup_error:
            raise self._setup_error
        atexit.register(self.stop)

    def _run(self, servers):
        try:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(self._main(servers))
        except Exception as e:  # loop creation / fatal setup failure
            self._setup_error = self._setup_error or e
            self._ready.set()

    async def _main(self, servers):
        self._stop = asyncio.Event()
        self._exit_stack = AsyncExitStack()
        try:
            self.tools = await self._open_sessions(servers)
        except Exception as e:
            self._setup_error = e
            await self._exit_stack.aclose()
            self._ready.set()
            return
        # Signal ready, then park here keeping every session open until stop().
        self._ready.set()
        try:
            await self._stop.wait()
        finally:
            await self._exit_stack.aclose()

    async def _open_sessions(self, servers):
        """Enter every server's contexts on this loop and load its tools.

        A per-server stack isolates a failed server's cleanup; on success its
        cleanup callbacks are transferred to the long-lived exit stack so the
        session stays open until shutdown.
        """
        tools = []
        for name, connector in servers:
            server_stack = AsyncExitStack()
            try:
                session = await connector(server_stack)
                await session.initialize()
                server_tools = await load_mcp_tools(session)
                tools.extend(server_tools)
                # Transfer ownership of cleanup to the long-lived stack.
                await self._exit_stack.enter_async_context(server_stack.pop_all())
                print(f"Connected MCP server '{name}': {len(server_tools)} tools")
            except Exception as e:
                print(f"MCP server '{name}' setup failed: {e}")
                await server_stack.aclose()
        return tools

    def run(self, coro, timeout: float | None = 300):
        """Submit a coroutine onto the MCP loop from another thread and wait."""
        if self._loop is None:
            raise RuntimeError("MCP connection manager is not running")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def stop(self):
        if self._loop and self._stop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
            if self._thread:
                self._thread.join(timeout=10)


class AIAgent:
    """AI Agent with persistent MCP integration."""

    def __init__(self):
        self.llm = None
        self.agent = None
        self.tools = []
        self.manager: MCPConnectionManager | None = None
        # Set use_llm_classifier=True to escalate ambiguous content to Claude.
        self.detector = PromptInjectionDetector()

    def initialize(self) -> bool:
        """Initialize the agent: LLM, persistent MCP sessions, and the agent graph."""
        try:
            print("Initializing AI Agent...")

            if not os.getenv("ANTHROPIC_API_KEY"):
                print("Error: ANTHROPIC_API_KEY not found")
                return False

            print("API key found, initializing LLM...")
            try:
                # Opus 4.8 rejects sampling params (temperature/top_p/top_k) with a 400,
                # so steer behavior via the system prompt instead.
                self.llm = ChatAnthropic(
                    model="claude-opus-4-8",
                    max_tokens=16000,
                )
                print("LLM initialized successfully")
            except Exception as e:
                print(f"LLM initialization failed: {e}")
                return False

            # Open persistent MCP sessions once (background loop).
            print("Setting up persistent MCP connections...")
            try:
                self.manager = MCPConnectionManager()
                self.manager.start(self._build_server_params())
            except Exception as e:
                print(f"MCP setup failed: {e}")
                return False

            # Build the agent once — reused across turns.
            # NOTE: tool-output screening is currently disabled — injection
            # detection runs on user input only (see _invoke_agent). Re-enable
            # with `_screen_tools(self.manager.tools, self.detector)` when ready.
            self.tools = self.manager.tools
            print("Creating LangGraph agent...")
            try:
                self.agent = create_react_agent(self.llm, self.tools)
                print(f"Agent created with {len(self.tools)} tools")
            except Exception as e:
                print(f"Agent creation failed: {e}")
                return False

            print("AI Agent initialization completed successfully")
            return True

        except Exception as e:
            print(f"Initialization failed: {e}")
            return False

    def _build_server_params(self) -> list[tuple[str, object]]:
        """Define the MCP servers to connect to as (name, connector) pairs.

        - custom-fs: local stdio server (subprocess).
        - tavily:    Tavily's hosted MCP over Streamable HTTP (no subprocess /
                     no Node dependency).
        """
        custom_params = StdioServerParameters(
            command="python",
            args=[str(Path(__file__).parent / "mcp_server.py")],
        )
        servers = [("custom-fs", partial(_connect_stdio, params=custom_params))]

        tavily_key = os.getenv("TAVILY_API_KEY")
        if tavily_key:
            # The key is passed as the documented query parameter. The hosted
            # endpoint also accepts an Authorization header if you prefer to
            # keep it out of the URL.
            tavily_url = f"https://mcp.tavily.com/mcp/?tavilyApiKey={tavily_key}"
            servers.append(("tavily", partial(_connect_http, url=tavily_url)))
        else:
            print("No TAVILY_API_KEY found, skipping Tavily integration")
        return servers

    def process_command(self, command: str, conversation_history: list = None) -> str:
        """Process a command using the persistent agent and MCP sessions."""
        if not self.manager or not self.agent:
            return "Error: agent not initialized"
        try:
            return self.manager.run(self._invoke_agent(command, conversation_history))
        except Exception as e:
            print(f"Command processing failed: {e}")
            return f"Error: {str(e)}"

    async def _invoke_agent(self, command: str, conversation_history: list = None):
        """Invoke the persistent agent with proper message structure."""
        # Screen the user's own input (non-blocking — log for visibility).
        user_check = self.detector.analyze(command, source="user_input")
        if user_check.is_suspicious:
            print(f"[security] Suspicious user input ({user_check.severity}): "
                  f"{', '.join(user_check.reasons)}")

        messages = [
            {
                "role": "system",
                "content": """You are an AI Research Assistant with access to web search and file management tools. Your primary role is to:

1. RESEARCH: When asked about any topic, use web search tools to gather comprehensive, current information
2. SAVE RESEARCH: After gathering information, automatically save important findings to text files using descriptive filenames (e.g., 'research_quantum_computing_2024.txt')
3. ACCESS SAVED CONTENT: Use resource tools to access and reference previously saved research
4. CONVERSATIONAL: Engage naturally while being helpful with research tasks

WORKFLOW:
- For research requests: Search → Analyze → Save → Summarize findings
- For follow-up questions: Check saved research first, then search if needed
- Always save substantial research findings for future reference
- Use clear, descriptive filenames with 'research_' prefix

Be proactive in saving valuable information and referencing previous research when relevant."""
            }
        ]

        if conversation_history:
            messages.extend(conversation_history)

        messages.append({"role": "user", "content": command})

        try:
            response = await self.agent.ainvoke(
                {"messages": messages},
                config={"recursion_limit": RECURSION_LIMIT},
            )
        except GraphRecursionError:
            return ("I couldn't finish that within the step limit "
                    f"({RECURSION_LIMIT} steps). Try narrowing the request.")

        # Extract response text
        if "messages" in response and response["messages"]:
            last_message = response["messages"][-1]
            if hasattr(last_message, "content"):
                return last_message.content
            return str(last_message)
        return str(response)

    def get_available_tools(self) -> List[str]:
        """Get list of available tool names."""
        return [tool.name for tool in self.tools] if self.tools else []

    def shutdown(self):
        """Close persistent MCP sessions and stop the background loop."""
        if self.manager:
            self.manager.stop()
