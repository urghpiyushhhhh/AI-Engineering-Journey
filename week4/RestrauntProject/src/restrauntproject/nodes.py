"""LangGraph nodes for the restaurant order management agent."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .menu import lookup_dish_stock
from .state import OrderState, UserIntent

UNRELATED_REFUSAL = (
    "I am an AI agent strictly for restaurant food ordering, not a general-purpose LLM. "
    "I cannot process unrelated requests."
)


def default_outcome_check(success_probability: float = 0.6) -> bool:
    """Return True with `success_probability` (60% success, 40% failure by default)."""
    return random.random() < success_probability


def _format_state_summary(state: OrderState) -> str:
    return (
        f"dish_name={state.get('dish_name', '')!r}, "
        f"required_quantity={state.get('required_quantity', 0)}, "
        f"available_quantity={state.get('available_quantity', 0)}, "
        f"status={state.get('status', '')!r}, "
        f"order_retry_attempts={state.get('order_retry_attempts', 0)}, "
        f"cook_retry_attempts={state.get('cook_retry_attempts', 0)}, "
        f"serve_retry_attempts={state.get('serve_retry_attempts', 0)}"
    )


def _generate_status_message(llm: Any, state: OrderState, instruction: str) -> str:
    """Ask the LLM to produce a concise customer-facing message from the current state."""
    prompt = [
        SystemMessage(
            content=(
                "You are a polite, concise restaurant order assistant. "
                "Generate the customer-facing message matching the given instruction and state. "
                "Do not invent dishes, quantities, or outcomes not present in the state."
            )
        ),
        HumanMessage(
            content=(
                f"Current order state: {_format_state_summary(state)}\n"
                f"Instruction: {instruction}"
            )
        ),
    ]
    response = llm.invoke(prompt)
    content = getattr(response, "content", "")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return instruction


def make_user_input_node(
    input_fn: Callable[[str], str] | None = None,
    on_ai_message: Callable[[str], None] | None = None,
) -> Callable[[OrderState], dict[str, Any]]:
    """Create the node that collects input from the user."""
    reader = input_fn or input

    def user_input(state: OrderState) -> dict[str, Any]:
        messages = state.get("messages", [])
        if messages and isinstance(messages[-1], AIMessage) and on_ai_message is not None:
            on_ai_message(str(messages[-1].content))

        status = state.get("status", "pending")
        if status == "pending":
            prompt = "Please enter your food order (one dish and quantity): "
        elif status == "partially_available":
            prompt = "Confirm partial quantity or enter a new order (or type 'cancel'): "
        elif status == "awaiting_quantity":
            prompt = "Please specify the quantity (or enter a new order): "
        else:
            prompt = "Please enter a valid food order (or type 'cancel'): "

        user_text = reader(prompt).strip()
        return {"messages": [HumanMessage(content=user_text)]}

    return user_input


def make_llm_node(
    llm: Any,
    on_ai_message: Callable[[str], None] | None = None,
) -> Callable[[OrderState], dict[str, Any]]:
    """Create the central LLM node that parses user orders and reacts to node outcomes."""
    structured_llm = llm.with_structured_output(UserIntent)

    def _emit(text: str) -> AIMessage:
        if on_ai_message is not None:
            on_ai_message(text)
        return AIMessage(content=text)

    def _handle_user_message(state: OrderState) -> dict[str, Any]:
        current_status = state.get("status", "pending")
        state_context = _format_state_summary(state)

        extraction_prompt = [
            SystemMessage(
                content=(
                    "You are a restaurant food ordering AI agent (NOT a general-purpose assistant).\n"
                    "Analyze the customer's latest message in light of the current state:\n"
                    f"{state_context}\n\n"
                    "Rules:\n"
                    "1. Only food ordering (a single dish and an integer quantity), confirming/rejecting a partial "
                    "order (when status is 'partially_available'), or cancelling an order is allowed.\n"
                    "2. If the user asks about anything unrelated to restaurant food ordering (coding, math, "
                    "general knowledge, weather, etc.), set intent='unrelated' and do NOT answer their query.\n"
                    "3. If status is 'partially_available' and the user agrees to proceed with the available "
                    "quantity (e.g. 'yes', 'go ahead', 'ok', 'confirm partial'), set intent='confirm_partial'.\n"
                    "4. If status is 'partially_available' and the user rejects the partial order and wants to "
                    "order again/something else without specifying the new dish+quantity yet, set intent='reject_partial'.\n"
                    "5. If the user wants a dish and provides a positive integer quantity (even if also rejecting "
                    "a partial order in the same message), set intent='new_order', dish_name=<dish>, quantity=<int>.\n"
                    "6. If the user names a dish without specifying quantity, set intent='missing_quantity' and "
                    "dish_name=<dish>.\n"
                    "7. If the user wants to quit/cancel completely without ordering anything else, set intent='cancel'."
                )
            ),
            *state.get("messages", []),
        ]

        parsed: UserIntent = structured_llm.invoke(extraction_prompt)

        if parsed.intent == "unrelated":
            remaining = max(0, state.get("order_retry_attempts", 0) - 1)
            if remaining <= 0:
                msg = (
                    f"{UNRELATED_REFUSAL} "
                    "You have exhausted all 3 order attempts. Ending session."
                )
                return {
                    "messages": [_emit(msg)],
                    "order_retry_attempts": 0,
                    "status": "exhausted",
                    "final_result": {
                        "completed": False,
                        "reason": "Order attempts exhausted after unrelated requests.",
                    },
                }
            msg = (
                f"{UNRELATED_REFUSAL} "
                f"Please enter a food order ({remaining} attempt(s) remaining)."
            )
            return {
                "messages": [_emit(msg)],
                "order_retry_attempts": remaining,
                "status": "unrelated",
            }

        if parsed.intent == "cancel":
            msg = parsed.reply.strip() or "Your order has been cancelled. Thank you for visiting!"
            return {
                "messages": [_emit(msg)],
                "status": "cancelled",
                "final_result": {
                    "completed": False,
                    "reason": "Order cancelled by the user.",
                },
            }

        if parsed.intent == "reject_partial":
            remaining = state.get("order_retry_attempts", 0)
            msg = (
                parsed.reply.strip()
                or f"No problem! What dish and quantity would you like to order instead? ({remaining} attempt(s) remaining)"
            )
            return {
                "messages": [_emit(msg)],
                "status": "awaiting_new_order",
            }

        if parsed.intent == "confirm_partial":
            avail = state.get("available_quantity", 0)
            if current_status == "partially_available" and avail > 0:
                dish = state.get("dish_name", "")
                msg = f"Got it! Confirming your partial order of {avail}x {dish}."
                return {
                    "messages": [_emit(msg)],
                    "required_quantity": avail,
                    "status": "checking",
                }
            msg = "There is no partial order available to confirm. Please specify a dish and quantity."
            return {
                "messages": [_emit(msg)],
                "status": "awaiting_quantity",
            }

        if parsed.intent == "missing_quantity" or (
            parsed.intent == "new_order" and parsed.quantity <= 0
        ):
            dish = parsed.dish_name.strip() or state.get("dish_name", "")
            msg = (
                parsed.reply.strip()
                or f"Please tell me how many servings of {dish or 'your dish'} you would like."
            )
            return {
                "messages": [_emit(msg)],
                "dish_name": dish,
                "status": "awaiting_quantity",
            }

        dish = parsed.dish_name.strip()
        if not dish:
            msg = "I couldn't catch the dish name. Please specify one dish and the quantity."
            return {
                "messages": [_emit(msg)],
                "status": "awaiting_quantity",
            }

        msg = f"Checking menu availability for {parsed.quantity}x {dish}..."
        return {
            "messages": [_emit(msg)],
            "dish_name": dish,
            "required_quantity": parsed.quantity,
            "status": "checking",
        }

    def _handle_node_result(state: OrderState) -> dict[str, Any]:
        status = state.get("status", "")
        dish = state.get("dish_name", "")
        req_qty = state.get("required_quantity", 0)
        avail_qty = state.get("available_quantity", 0)
        order_left = state.get("order_retry_attempts", 0)
        cook_left = state.get("cook_retry_attempts", 0)
        serve_left = state.get("serve_retry_attempts", 0)

        if status == "confirmed":
            msg = _generate_status_message(
                llm,
                state,
                f"Inform the user that {req_qty}x {dish} is confirmed and now being sent to the kitchen to cook.",
            )
            return {"messages": [_emit(msg)]}

        if status == "partially_available":
            if order_left <= 0:
                msg = _generate_status_message(
                    llm,
                    state,
                    f"Apologize that only {avail_qty}x {dish} is available (requested {req_qty}) "
                    "and order retry attempts are exhausted (0 left). Inform the user the order cannot be completed.",
                )
                return {
                    "messages": [_emit(msg)],
                    "status": "exhausted",
                    "final_result": {
                        "completed": False,
                        "reason": (
                            f"Order retries exhausted after partial availability for '{dish}' "
                            f"(requested {req_qty}, available {avail_qty})."
                        ),
                    },
                }
            msg = _generate_status_message(
                llm,
                state,
                f"Tell the user only {avail_qty}x {dish} is available instead of {req_qty}. "
                f"Ask whether they want to proceed with {avail_qty} or place a new order "
                f"({order_left} attempt(s) remaining).",
            )
            return {"messages": [_emit(msg)]}

        if status == "not_available":
            if order_left <= 0:
                msg = _generate_status_message(
                    llm,
                    state,
                    f"Apologize that '{dish}' is not available and all order retry attempts are exhausted (0 left).",
                )
                return {
                    "messages": [_emit(msg)],
                    "status": "exhausted",
                    "final_result": {
                        "completed": False,
                        "reason": f"Order retries exhausted; '{dish}' was not available.",
                    },
                }
            msg = _generate_status_message(
                llm,
                state,
                f"Tell the user '{dish}' is not available (available quantity: 0). "
                f"Ask them to place a new order ({order_left} attempt(s) remaining).",
            )
            return {"messages": [_emit(msg)]}

        if status == "ready":
            msg = _generate_status_message(
                llm,
                state,
                f"Tell the user {req_qty}x {dish} is cooked and ready, and is now being served.",
            )
            return {"messages": [_emit(msg)]}

        if status == "cook_failed":
            if cook_left <= 0:
                msg = _generate_status_message(
                    llm,
                    state,
                    f"Apologize that cooking '{dish}' failed and cook retry attempts are exhausted (0 left). "
                    "Issue a full refund and end the order.",
                )
                return {
                    "messages": [_emit(msg)],
                    "status": "refunded",
                    "final_result": {
                        "completed": False,
                        "reason": f"Cooking failed for '{dish}' after exhausting cook retry attempts; refund issued.",
                    },
                }
            msg = _generate_status_message(
                llm,
                state,
                f"Inform the user that cooking '{dish}' encountered a failure and is being retried "
                f"({cook_left} cook attempt(s) remaining).",
            )
            return {"messages": [_emit(msg)]}

        if status == "complete":
            msg = _generate_status_message(
                llm,
                state,
                f"Tell the user 'Your order is complete!' for {req_qty}x {dish}.",
            )
            return {
                "messages": [_emit(msg)],
                "final_result": {
                    "completed": True,
                    "reason": f"Order for {req_qty}x '{dish}' was confirmed, cooked, and served successfully.",
                },
            }

        if status == "serve_failed":
            if serve_left <= 0:
                msg = _generate_status_message(
                    llm,
                    state,
                    f"Apologize that serving '{dish}' failed and serve retry attempts are exhausted (0 left). "
                    "Issue a full refund and end the order.",
                )
                return {
                    "messages": [_emit(msg)],
                    "status": "refunded",
                    "final_result": {
                        "completed": False,
                        "reason": f"Serving failed for '{dish}' after exhausting serve retry attempts; refund issued.",
                    },
                }
            if cook_left <= 0:
                msg = _generate_status_message(
                    llm,
                    state,
                    f"Apologize that serving '{dish}' failed and cook retry attempts are already exhausted (0 left), "
                    "so the dish cannot be re-cooked. Issue a full refund and end the order.",
                )
                return {
                    "messages": [_emit(msg)],
                    "status": "refunded",
                    "final_result": {
                        "completed": False,
                        "reason": (
                            f"Serving failed for '{dish}' and cook retry attempts were already exhausted; "
                            "refund issued."
                        ),
                    },
                }
            msg = _generate_status_message(
                llm,
                state,
                f"Inform the user that serving '{dish}' failed ({serve_left} serve attempt(s) remaining), "
                f"so the kitchen is re-cooking the order ({cook_left} cook attempt(s) remaining) before serving again.",
            )
            return {"messages": [_emit(msg)]}

        fallback = f"Unexpected state status '{status}'."
        return {
            "messages": [_emit(fallback)],
            "final_result": {"completed": False, "reason": fallback},
        }

    def llm_node(state: OrderState) -> dict[str, Any]:
        messages = state.get("messages", [])
        if messages and isinstance(messages[-1], HumanMessage):
            return _handle_user_message(state)
        return _handle_node_result(state)

    return llm_node


def make_order_confirm_node(menu: dict[str, int]) -> Callable[[OrderState], dict[str, Any]]:
    """Create the `order_confirm` node that checks dish availability against the menu."""

    def order_confirm(state: OrderState) -> dict[str, Any]:
        canonical_name, stock = lookup_dish_stock(menu, state.get("dish_name", ""))
        required = state.get("required_quantity", 0)

        if stock <= 0:
            return {
                "dish_name": canonical_name,
                "available_quantity": 0,
                "status": "not_available",
                "order_retry_attempts": max(0, state.get("order_retry_attempts", 0) - 1),
            }

        if stock < required:
            return {
                "dish_name": canonical_name,
                "available_quantity": stock,
                "status": "partially_available",
                "order_retry_attempts": max(0, state.get("order_retry_attempts", 0) - 1),
            }

        return {
            "dish_name": canonical_name,
            "available_quantity": stock,
            "status": "confirmed",
        }

    return order_confirm


def make_cook_node(
    cook_success_fn: Callable[[], bool] | None = None,
) -> Callable[[OrderState], dict[str, Any]]:
    """Create the `cook` node (60% success, 40% failure).

    Deducts `cook_retry_attempts` on failure, and also when `cook` is recalled after `serve` fails.
    """
    check_success = cook_success_fn or (lambda: default_outcome_check(0.6))

    def cook(state: OrderState) -> dict[str, Any]:
        recalled_after_serve = state.get("status") == "serve_failed"
        remaining = state.get("cook_retry_attempts", 0)

        if check_success():
            if recalled_after_serve:
                remaining = max(0, remaining - 1)
            return {
                "status": "ready",
                "cook_retry_attempts": remaining,
            }
        return {
            "status": "cook_failed",
            "cook_retry_attempts": max(0, remaining - 1),
        }

    return cook


def make_serve_node(
    serve_success_fn: Callable[[], bool] | None = None,
) -> Callable[[OrderState], dict[str, Any]]:
    """Create the `serve` node (60% success, 40% failure; deducts retry counter on failure)."""
    check_success = serve_success_fn or (lambda: default_outcome_check(0.6))

    def serve(state: OrderState) -> dict[str, Any]:
        if check_success():
            return {"status": "complete"}
        return {
            "status": "serve_failed",
            "serve_retry_attempts": max(0, state.get("serve_retry_attempts", 0) - 1),
        }

    return serve
