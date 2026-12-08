"""Shared tools, client initialization, token tracking, and tool-calling loop."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
import operator
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

from dotenv import find_dotenv, load_dotenv
from groq import Groq, RateLimitError
from tavily import TavilyClient


def _load_env() -> None:
    """Load environment variables from the nearest .env file upward."""
    env_path = find_dotenv(usecwd=True)
    if not env_path:
        # Fallback: search upward from this file's directory (e.g. repo root d:\AIEngineer\.env)
        for parent in Path(__file__).resolve().parents:
            candidate = parent / ".env"
            if candidate.is_file():
                env_path = str(candidate)
                break
    load_dotenv(dotenv_path=env_path or None)


_load_env()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")
if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found in .env file")

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

groq_client = Groq(api_key=GROQ_API_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


@dataclass
class TokenUsage:
    """Tracks prompt, completion, and total token usage across LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add_response(self, response: Any) -> None:
        """Accumulate token counts from a Groq chat completion response."""
        self.llm_calls += 1
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.total_tokens += getattr(usage, "total_tokens", 0) or 0

    def __iadd__(self, other: TokenUsage) -> TokenUsage:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.llm_calls += other.llm_calls
        return self

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            llm_calls=self.llm_calls + other.llm_calls,
        )


@dataclass
class AgentResult:
    """Return value from an ask_*_llm call including answer and token usage."""

    answer: str
    usage: TokenUsage
    attempts_used: int


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_node(node: ast.AST) -> float | int:
    """Safely evaluate an AST node containing arithmetic expressions and basic math functions."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTANTS:
        return _SAFE_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _eval_math_node(node.operand)
        return _UNARY_OPERATORS[type(node.op)](operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCTIONS
        and not node.keywords
    ):
        args = [_eval_math_node(arg) for arg in node.args]
        return _SAFE_FUNCTIONS[node.func.id](*args)
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def chat_completion_with_retry(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str = "auto",
    max_retries: int = 5,
) -> Any:
    """Call Groq chat completions with automatic backoff on 429 TPM rate limits."""
    for retry in range(max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": MODEL_NAME,
                "messages": messages,
            }
            if tools is not None:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice
            return groq_client.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            if retry == max_retries:
                raise
            match = re.search(r"try again in ([0-9.]+)s", str(exc))
            wait_seconds = (float(match.group(1)) + 0.5) if match else (2.0 * (retry + 1))
            wait_seconds = min(max(wait_seconds, 1.0), 30.0)
            print(f"  [RateLimit] Waiting {wait_seconds:.1f}s before retry ({retry + 1}/{max_retries})...", flush=True)
            time.sleep(wait_seconds)


def web_search(query: str) -> str:
    """Search the web using Tavily and return the summarized answer and top results."""
    try:
        response = tavily_client.search(
            query=query,
            max_results=2,
            include_answer=True,
        )
    except Exception as exc:
        return f"Web search error: {exc}"

    parts: list[str] = []
    answer = response.get("answer")
    if answer:
        parts.append(f"Answer: {answer}")

    results = response.get("results") or []
    for item in results:
        title = item.get("title", "")
        url = item.get("url", "")
        content = (item.get("content", "") or "")[:400]
        parts.append(f"- {title} ({url}): {content}")

    return "\n".join(parts) if parts else "No results found."


def calculate(expression: str) -> str:
    """Evaluate a Python math expression safely and return the result as a string."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_math_node(tree)
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web using Tavily to find up-to-date information, "
            "statistics, real-world facts, or current events."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up on the web.",
                }
            },
            "required": ["query"],
        },
    },
}

CALCULATE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Evaluate a Python arithmetic expression (+, -, *, /, //, %, **, "
            "abs, round, min, max, pow, sqrt) such as '(125.4 - 84.5) / 84.5 * 100'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A math expression string to evaluate.",
                }
            },
            "required": ["expression"],
        },
    },
}


def run_tool_loop(
    system_prompt: str,
    user_query: str,
    tools: list[dict[str, Any]],
    available_tools: dict[str, Callable[..., str]],
    max_attempts: int = 5,
    agent_label: str = "Agent",
    verbose: bool = True,
) -> AgentResult:
    """Run a Groq tool-calling loop up to max_attempts turns and track token usage."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]
    usage = TokenUsage()

    for attempt in range(1, max_attempts + 1):
        if attempt == max_attempts and attempt > 1:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Final attempt: do not call any more tools. "
                        "Provide your complete final answer now using the tool results above."
                    ),
                }
            )

        response = chat_completion_with_retry(
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        usage.add_response(response)

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            return AgentResult(
                answer=assistant_message.content or "",
                usage=usage,
                attempts_used=attempt,
            )

        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_fn = available_tools.get(tool_name)

            if verbose:
                print(
                    f"  [{agent_label} | attempt {attempt}/{max_attempts}] "
                    f"calling tool '{tool_name}' with {tool_call.function.arguments}",
                    flush=True,
                )

            if tool_fn is None:
                tool_result = f"Error: unknown tool '{tool_name}'"
            else:
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    tool_result = tool_fn(**arguments)
                except Exception as exc:
                    tool_result = f"Error executing '{tool_name}': {exc}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": str(tool_result),
                }
            )

    return AgentResult(
        answer="Reached maximum attempts without producing a final answer.",
        usage=usage,
        attempts_used=max_attempts,
    )
