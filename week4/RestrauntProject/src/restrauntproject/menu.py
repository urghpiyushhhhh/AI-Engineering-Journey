"""Restaurant menu and fuzzy lookup utilities."""

from difflib import get_close_matches

DEFAULT_MENU: dict[str, int] = {
    "burger": 10,
    "pizza": 20,
    "momos": 20,
}


def lookup_dish_stock(
    menu: dict[str, int],
    dish_name: str,
    cutoff: float = 0.7,
) -> tuple[str, int]:
    """Find a dish on the menu using exact or fuzzy matching.

    Returns (canonical_name, available_qty), or (dish_name.strip(), 0) if no match.
    """
    normalized_menu = {
        " ".join(k.strip().lower().split()): (k.strip(), max(0, int(v)))
        for k, v in menu.items()
    }
    query = " ".join(dish_name.strip().lower().split())
    if not query:
        return "", 0

    if query in normalized_menu:
        return normalized_menu[query]

    matches = get_close_matches(query, list(normalized_menu.keys()), n=1, cutoff=cutoff)
    if matches:
        return normalized_menu[matches[0]]

    return dish_name.strip(), 0
