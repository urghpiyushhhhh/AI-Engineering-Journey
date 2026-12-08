"""Single-agent system with one Groq LLM and two tools (web_search, calculate)."""

from __future__ import annotations

from day20.tools import (
    CALCULATE_TOOL,
    WEB_SEARCH_TOOL,
    AgentResult,
    calculate,
    run_tool_loop,
    web_search,
)

SINGLE_AGENT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to two tools: `web_search` (Tavily) "
    "and `calculate` (Python math calculator). "
    "Use `web_search` to look up external facts and `calculate` for all arithmetic. "
    "IMPORTANT: You have a strict limit of 5 attempts total. "
    "Call multiple tools in parallel in the same turn whenever possible "
    "(e.g., all needed `web_search` calls in turn 1, all needed `calculate` calls in turn 2). "
    "Once Tavily returns a clear figure, accept it immediately—do not run redundant verification "
    "searches—and return a clear, concise final answer."
)


def ask_llm(query: str, max_attempts: int = 5, verbose: bool = True) -> AgentResult:
    """Single-agent entry point: one LLM decides which tools to call up to max_attempts."""
    return run_tool_loop(
        system_prompt=SINGLE_AGENT_SYSTEM_PROMPT,
        user_query=query,
        tools=[WEB_SEARCH_TOOL, CALCULATE_TOOL],
        available_tools={
            "web_search": web_search,
            "calculate": calculate,
        },
        max_attempts=max_attempts,
        agent_label="SingleAgent",
        verbose=verbose,
    )
