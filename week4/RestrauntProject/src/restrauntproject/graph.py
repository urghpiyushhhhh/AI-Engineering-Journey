"""LangGraph workflow assembly and CLI runner for the restaurant order agent."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from .menu import DEFAULT_MENU
from .nodes import (
    make_cook_node,
    make_llm_node,
    make_order_confirm_node,
    make_serve_node,
    make_user_input_node,
)
from .state import OrderState, create_initial_state


def route_from_llm(state: OrderState) -> str:
    """Determine the next node from `llm_node` based on state status and retry counters."""
    status = state.get("status", "")

    if status in {"cancelled", "exhausted", "refunded", "complete"}:
        return END
    if status == "checking":
        return "order_confirm"
    if status in {"unrelated", "awaiting_quantity", "awaiting_new_order", "partially_available", "not_available"}:
        return "user_input"
    if status == "confirmed":
        return "cook"
    if status == "ready":
        return "serve"
    if status == "cook_failed":
        return "cook" if state.get("cook_retry_attempts", 0) > 0 else END
    if status == "serve_failed":
        if state.get("serve_retry_attempts", 0) > 0 and state.get("cook_retry_attempts", 0) > 0:
            return "cook"
        return END
    return END


def create_default_llm(model: str = "openai/gpt-oss-120b") -> ChatGroq:
    """Create the default Groq LLM instance from `.env`."""
    load_dotenv(find_dotenv())
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env or environment variables.")
    return ChatGroq(model=model, api_key=api_key, temperature=0)


def build_graph(
    menu: dict[str, int] | None = None,
    llm: Any | None = None,
    input_fn: Callable[[str], str] | None = None,
    cook_success_fn: Callable[[], bool] | None = None,
    serve_success_fn: Callable[[], bool] | None = None,
    on_ai_message: Callable[[str], None] | None = None,
):
    """Compile and return the restaurant order management LangGraph."""
    active_menu = DEFAULT_MENU if menu is None else menu
    active_llm = llm if llm is not None else create_default_llm()

    builder = StateGraph(OrderState)
    builder.add_node("user_input", make_user_input_node(input_fn=input_fn))
    builder.add_node("llm_node", make_llm_node(llm=active_llm, on_ai_message=on_ai_message))
    builder.add_node("order_confirm", make_order_confirm_node(menu=active_menu))
    builder.add_node("cook", make_cook_node(cook_success_fn=cook_success_fn))
    builder.add_node("serve", make_serve_node(serve_success_fn=serve_success_fn))

    builder.set_entry_point("user_input")
    builder.add_edge("user_input", "llm_node")
    builder.add_conditional_edges(
        "llm_node",
        route_from_llm,
        {
            "user_input": "user_input",
            "order_confirm": "order_confirm",
            "cook": "cook",
            "serve": "serve",
            END: END,
        },
    )
    builder.add_edge("order_confirm", "llm_node")
    builder.add_edge("cook", "llm_node")
    builder.add_edge("serve", "llm_node")

    return builder.compile()


def run_interactive(menu: dict[str, int] | None = None) -> OrderState:
    """Run an interactive terminal session for ordering food."""
    active_menu = DEFAULT_MENU if menu is None else menu
    print("=== Restaurant Order AI Agent ===")
    print("Menu (item: available qty):")
    for item, qty in active_menu.items():
        print(f"  - {item.title()}: {qty}")
    print()

    graph = build_graph(
        menu=active_menu,
        on_ai_message=lambda msg: print(f"\nAgent: {msg}"),
    )
    final_state = graph.invoke(create_initial_state())

    print("\n=== Final Result ===")
    print(f"Status: {final_state.get('status')}")
    print(f"Result: {final_state.get('final_result')}")
    return final_state

