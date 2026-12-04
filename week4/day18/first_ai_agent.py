import ast
import json
import operator
import os

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient


# Load API keys from .env
load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY not found in .env file")

client = Groq(api_key=my_api_key)
tavily_client = TavilyClient(api_key=tavily_api_key)
model = "openai/gpt-oss-120b"


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> float | int:
    """Safely evaluate an AST node containing basic arithmetic operations."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _eval_math_node(node.operand)
        return _UNARY_OPERATORS[type(node.op)](operand)
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def web_search(query: str) -> str:
    """Search the web using Tavily and return the summarized answer and top results."""
    try:
        response = tavily_client.search(
            query=query,
            max_results=3,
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
        content = item.get("content", "")
        parts.append(f"- {title} ({url}): {content}")

    return "\n".join(parts) if parts else "No results found."


def calculate(expression: str) -> str:
    """Evaluate a basic math expression string like '2 * 2' and return the answer."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_math_node(tree)
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using Tavily to find up-to-date information, "
                "real-world facts, or current events."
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
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Perform basic arithmetic calculations (+, -, *, /, //, %, **) "
                "on a math expression string such as '2 * 2'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression string to evaluate, e.g. '2 * 2'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

available_tools = {
    "web_search": web_search,
    "calculate": calculate,
}


def run_agent(user_query: str, max_steps: int = 5) -> str:
    """Send a query to the Groq LLM, execute any requested tool calls, and return the final answer."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI agent. Use the `calculate` tool for math calculations "
                "and the `web_search` tool when you need current or external information from the web. "
                "If no tool is needed, answer directly."
            ),
        },
        {"role": "user", "content": user_query},
    ]

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            return assistant_message.content or ""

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

    return "Reached maximum tool-calling steps without a final answer."


if __name__ == "__main__":
    user_input = input("Enter your query: ").strip()
    if user_input:
        answer = run_agent(user_input)
        print("\nAnswer:", answer)

