"""Multi-agent system without LangGraph: manager LLM + search LLM + calc LLM + notes file."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from day20.tools import (
    CALCULATE_TOOL,
    WEB_SEARCH_TOOL,
    AgentResult,
    TokenUsage,
    calculate,
    chat_completion_with_retry,
    run_tool_loop,
    web_search,
)

DEFAULT_NOTES_FILE = Path(__file__).resolve().parents[2] / "manager_notes.md"

SEARCH_LLM_SYSTEM_PROMPT = (
    "You are a dedicated Web Search Specialist LLM. "
    "Your role is ONLY to gather facts and numerical data from the web using `web_search`. "
    "You do not perform math calculations. "
    "Call `web_search` in parallel if multiple entities are requested, accept clear "
    "figures from the first search results without redundant searches, and return the "
    "concise facts immediately."
)

CALC_LLM_SYSTEM_PROMPT = (
    "You are a dedicated Python Calculator Specialist LLM. "
    "Your role is ONLY to evaluate mathematical expressions using `calculate`. "
    "Never do arithmetic in your head—call `calculate` (batching independent expressions "
    "in one turn when possible) and return the exact computed results concisely."
)

MANAGER_LLM_SYSTEM_PROMPT = (
    "You are the Manager LLM coordinating two helper LLMs: "
    "`ask_search_llm` (web search specialist) and `ask_calc_llm` (calculator specialist). "
    "Your ONLY job is to decide which helper LLM to call next based on the user's query "
    "and the recorded helper responses in the notes file, and finally synthesize the final answer "
    "once all required searches and calculations are complete. "
    "Do NOT invent facts or do math calculations yourself—delegate web lookups to "
    "`ask_search_llm` and math computations to `ask_calc_llm`. "
    "Keep delegated instructions concise, do not repeat a helper call if the answer is already "
    "in the notes, and once both facts and calculations are in the notes, reply directly with the final answer."
)

MANAGER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ask_search_llm",
            "description": (
                "Delegate a web research or fact-finding task to the Search Helper LLM "
                "(which has access to Tavily web search)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Clear search instruction for the Search Helper LLM.",
                    }
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_calc_llm",
            "description": (
                "Delegate a mathematical calculation task to the Calculator Helper LLM "
                "(which has access to the Python calculator)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": (
                            "Clear calculation instruction including all exact numbers "
                            "needed by the Calculator Helper LLM."
                        ),
                    }
                },
                "required": ["task"],
            },
        },
    },
]


@dataclass
class MultiAgentResult:
    """Aggregated result and per-agent token breakdown for the multi-agent run."""

    answer: str
    manager_usage: TokenUsage
    search_usage: TokenUsage
    calc_usage: TokenUsage
    notes_file: Path
    attempts_used: int

    @property
    def total_usage(self) -> TokenUsage:
        return self.manager_usage + self.search_usage + self.calc_usage


def ask_search_llm(task: str, max_attempts: int = 5, verbose: bool = True) -> AgentResult:
    """Helper LLM with exclusive access to the Tavily web_search tool."""
    return run_tool_loop(
        system_prompt=SEARCH_LLM_SYSTEM_PROMPT,
        user_query=task,
        tools=[WEB_SEARCH_TOOL],
        available_tools={"web_search": web_search},
        max_attempts=max_attempts,
        agent_label="SearchLLM",
        verbose=verbose,
    )


def ask_calc_llm(task: str, max_attempts: int = 5, verbose: bool = True) -> AgentResult:
    """Helper LLM with exclusive access to the Python calculator tool."""
    return run_tool_loop(
        system_prompt=CALC_LLM_SYSTEM_PROMPT,
        user_query=task,
        tools=[CALCULATE_TOOL],
        available_tools={"calculate": calculate},
        max_attempts=max_attempts,
        agent_label="CalcLLM",
        verbose=verbose,
    )


def _init_notes_file(notes_path: Path, query: str) -> None:
    """Create or reset the manager's notes file for a new query."""
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text(
        f"# Manager Notes\n\n## User Query\n{query}\n\n## Helper LLM Responses\n",
        encoding="utf-8",
    )


def _append_note(notes_path: Path, step: int, helper_name: str, task: str, response: str) -> None:
    """Append a helper LLM's task and response to the manager's notes file."""
    entry = (
        f"\n### Step {step} - {helper_name}\n"
        f"- **Task:** {task}\n"
        f"- **Response:**\n{response}\n"
    )
    with notes_path.open("a", encoding="utf-8") as handle:
        handle.write(entry)


def ask_manager_llm(
    query: str,
    notes_file: Path | str | None = None,
    max_attempts: int = 10,
    verbose: bool = True,
) -> MultiAgentResult:
    """Manager LLM that reads/updates a notes file and routes work to search/calc LLMs."""
    notes_path = Path(notes_file) if notes_file is not None else DEFAULT_NOTES_FILE
    _init_notes_file(notes_path, query)

    manager_usage = TokenUsage()
    search_usage = TokenUsage()
    calc_usage = TokenUsage()
    step_counter = 0

    for attempt in range(1, max_attempts + 1):
        notes_content = notes_path.read_text(encoding="utf-8")
        messages = [
            {"role": "system", "content": MANAGER_LLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original User Query:\n{query}\n\n"
                    f"Current Notes File (`{notes_path.name}`):\n{notes_content}\n\n"
                    "Decide which helper LLM to call next, or provide the final answer if complete."
                ),
            },
        ]

        response = chat_completion_with_retry(
            messages=messages,
            tools=MANAGER_TOOLS,
            tool_choice="auto",
        )
        manager_usage.add_response(response)

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            return MultiAgentResult(
                answer=assistant_message.content or "",
                manager_usage=manager_usage,
                search_usage=search_usage,
                calc_usage=calc_usage,
                notes_file=notes_path,
                attempts_used=attempt,
            )

        for tool_call in tool_calls:
            helper_name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            task = str(arguments.get("task", "")).strip()

            step_counter += 1
            if verbose:
                print(
                    f"  [ManagerLLM | attempt {attempt}/{max_attempts}] "
                    f"delegating to '{helper_name}' -> {task}",
                    flush=True,
                )

            if helper_name == "ask_search_llm":
                helper_result = ask_search_llm(task, max_attempts=5, verbose=verbose)
                search_usage += helper_result.usage
                _append_note(notes_path, step_counter, "ask_search_llm", task, helper_result.answer)
            elif helper_name == "ask_calc_llm":
                helper_result = ask_calc_llm(task, max_attempts=5, verbose=verbose)
                calc_usage += helper_result.usage
                _append_note(notes_path, step_counter, "ask_calc_llm", task, helper_result.answer)
            else:
                _append_note(
                    notes_path,
                    step_counter,
                    helper_name,
                    task,
                    f"Error: unknown helper '{helper_name}'",
                )

    return MultiAgentResult(
        answer="Manager reached maximum attempts without producing a final answer.",
        manager_usage=manager_usage,
        search_usage=search_usage,
        calc_usage=calc_usage,
        notes_file=notes_path,
        attempts_used=max_attempts,
    )
