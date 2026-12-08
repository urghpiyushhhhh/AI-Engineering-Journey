from .graph import build_graph, run_interactive
from .menu import DEFAULT_MENU
from .state import OrderState, create_initial_state


def main() -> None:
    run_interactive()


__all__ = [
    "DEFAULT_MENU",
    "OrderState",
    "build_graph",
    "create_initial_state",
    "main",
    "run_interactive",
]
