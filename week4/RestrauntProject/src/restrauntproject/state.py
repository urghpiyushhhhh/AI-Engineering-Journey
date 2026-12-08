from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class FinalResult(TypedDict):
    completed: bool
    reason: str


class OrderState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    dish_name: str
    required_quantity: int
    available_quantity: int
    status: str
    order_retry_attempts: int
    cook_retry_attempts: int
    serve_retry_attempts: int
    final_result: FinalResult


class UserIntent(BaseModel):
    """Structured interpretation of the customer's latest message."""

    intent: Literal[
        "new_order",
        "confirm_partial",
        "reject_partial",
        "cancel",
        "missing_quantity",
        "unrelated",
    ] = Field(
        description=(
            "Use 'new_order' when the user specifies a dish and a positive integer quantity. "
            "Use 'confirm_partial' ONLY when the previous status is 'partially_available' and "
            "the user agrees to proceed with the available quantity. "
            "Use 'reject_partial' when the user declines the partial quantity and wants to "
            "order a different dish instead (without naming the new dish and quantity yet). "
            "Use 'cancel' ONLY when the user wants to quit/abandon the order completely. "
            "Use 'missing_quantity' when the user asks for a dish without specifying a quantity. "
            "Use 'unrelated' when the message is not about ordering food from a restaurant."
        )
    )
    dish_name: str = Field(
        default="",
        description="Name of the dish requested by the user (empty if not applicable).",
    )
    quantity: int = Field(
        default=0,
        description="Positive integer quantity requested by the user (0 if not specified or not applicable).",
    )
    reply: str = Field(
        default="",
        description=(
            "Helpful message to show the user for 'unrelated', 'cancel', or 'missing_quantity' intents."
        ),
    )


def create_initial_state() -> dict[str, Any]:
    """Return the default initial state for a restaurant order session."""
    return {
        "messages": [],
        "dish_name": "",
        "required_quantity": 0,
        "available_quantity": 0,
        "status": "pending",
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "final_result": {"completed": False, "reason": ""},
    }

