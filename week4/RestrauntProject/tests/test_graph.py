import unittest

from langchain_core.messages import AIMessage

from restrauntproject.graph import build_graph
from restrauntproject.menu import DEFAULT_MENU, lookup_dish_stock
from restrauntproject.state import UserIntent, create_initial_state


class FakeStructuredLLM:
    def __init__(self, intents: list[UserIntent]):
        self._intents = iter(intents)

    def invoke(self, _messages):
        return next(self._intents)


class FakeLLM:
    """Deterministic LLM double for testing graph transitions and retry logic."""

    def __init__(self, intents: list[UserIntent]):
        self._structured = FakeStructuredLLM(intents)

    def with_structured_output(self, _schema):
        return self._structured

    def invoke(self, messages):
        last_content = messages[-1].content if messages else ""
        return AIMessage(content=f"[LLM] {last_content}")


def make_sequence(outcomes: list[bool]):
    it = iter(outcomes)
    return lambda: next(it)


def make_inputs(lines: list[str]):
    it = iter(lines)
    return lambda _prompt: next(it)


class RestaurantGraphTests(unittest.TestCase):
    def test_fuzzy_menu_lookup(self):
        self.assertEqual(lookup_dish_stock(DEFAULT_MENU, "bugrer"), ("burger", 10))
        self.assertEqual(lookup_dish_stock(DEFAULT_MENU, "piza"), ("pizza", 20))
        self.assertEqual(lookup_dish_stock(DEFAULT_MENU, "momo"), ("momos", 20))
        self.assertEqual(lookup_dish_stock(DEFAULT_MENU, "sushi"), ("sushi", 0))

    def test_happy_path_confirmed_cook_serve_with_fuzzy_dish(self):
        llm = FakeLLM([UserIntent(intent="new_order", dish_name="piza", quantity=4)])
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["4 piza"]),
            cook_success_fn=make_sequence([True]),
            serve_success_fn=make_sequence([True]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["dish_name"], "pizza")
        self.assertEqual(result["available_quantity"], 20)
        self.assertEqual(result["cook_retry_attempts"], 2)
        self.assertEqual(result["serve_retry_attempts"], 2)
        self.assertTrue(result["final_result"]["completed"])

    def test_unrelated_request_deducts_retry_then_recovers(self):
        llm = FakeLLM(
            [
                UserIntent(intent="unrelated"),
                UserIntent(intent="new_order", dish_name="burger", quantity=2),
            ]
        )
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["What is the capital of France?", "2 burger"]),
            cook_success_fn=make_sequence([True]),
            serve_success_fn=make_sequence([True]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["order_retry_attempts"], 2)
        self.assertTrue(result["final_result"]["completed"])

    def test_unrelated_requests_exhaust_all_three_attempts(self):
        llm = FakeLLM(
            [
                UserIntent(intent="unrelated"),
                UserIntent(intent="unrelated"),
                UserIntent(intent="unrelated"),
            ]
        )
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["weather?", "2+2?", "tell a joke"]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "exhausted")
        self.assertEqual(result["order_retry_attempts"], 0)
        self.assertFalse(result["final_result"]["completed"])

    def test_partial_order_confirmed_by_user(self):
        llm = FakeLLM(
            [
                UserIntent(intent="new_order", dish_name="bugrer", quantity=15),
                UserIntent(intent="confirm_partial"),
            ]
        )
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["15 bugrer", "yes go ahead with 10"]),
            cook_success_fn=make_sequence([True]),
            serve_success_fn=make_sequence([True]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["dish_name"], "burger")
        self.assertEqual(result["required_quantity"], 10)
        self.assertEqual(result["order_retry_attempts"], 2)
        self.assertTrue(result["final_result"]["completed"])

    def test_tc1_unrelated_then_partial_rejected_then_unavailable_ends_due_to_order_retry(self):
        """TC1: unrelated -> partial -> reject partial & reorder -> unavailable -> END (order retry exhausted)."""
        llm = FakeLLM(
            [
                UserIntent(intent="unrelated"),
                UserIntent(intent="new_order", dish_name="burger", quantity=15),
                UserIntent(intent="reject_partial"),
                UserIntent(intent="new_order", dish_name="sushi", quantity=2),
            ]
        )
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(
                [
                    "What is the weather today?",
                    "15 burger",
                    "no I don't want partial, I want to order again",
                    "2 sushi",
                ]
            ),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "exhausted")
        self.assertEqual(result["order_retry_attempts"], 0)
        self.assertEqual(result["available_quantity"], 0)
        self.assertFalse(result["final_result"]["completed"])

    def test_tc2_available_cook_fails_once_retries_serve_fails_recooks_succeeds(self):
        """TC2: available -> cook fails -> cook retries & succeeds -> serve fails -> cook called again & succeeds -> serve succeeds."""
        llm = FakeLLM([UserIntent(intent="new_order", dish_name="pizza", quantity=5)])
        cook_calls = []
        serve_calls = []

        def cook_fn():
            cook_calls.append(1)
            # Fail 1st cook, succeed 2nd (cook retry), succeed 3rd (recall after serve fail)
            return len(cook_calls) != 1

        def serve_fn():
            serve_calls.append(1)
            # Fail 1st serve, succeed 2nd serve
            return len(serve_calls) != 1

        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["5 pizza"]),
            cook_success_fn=cook_fn,
            serve_success_fn=serve_fn,
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(len(cook_calls), 3)
        self.assertEqual(len(serve_calls), 2)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["cook_retry_attempts"], 0)
        self.assertEqual(result["serve_retry_attempts"], 1)
        self.assertTrue(result["final_result"]["completed"])

    def test_tc3_partial_rejected_then_available_cook_retry_serve_fails_twice_overall_fails(self):
        """TC3: partial -> reject -> available -> cook fails -> cook succeeds -> serve fails -> cook recall passes -> serve fails -> END (no further cook)."""
        llm = FakeLLM(
            [
                UserIntent(intent="new_order", dish_name="burger", quantity=15),
                UserIntent(intent="reject_partial"),
                UserIntent(intent="new_order", dish_name="momos", quantity=5),
            ]
        )
        cook_calls = []
        serve_calls = []

        def cook_fn():
            cook_calls.append(1)
            return len(cook_calls) != 1

        def serve_fn():
            serve_calls.append(1)
            return False

        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(
                [
                    "15 burger",
                    "no I want to order something else",
                    "5 momos",
                ]
            ),
            cook_success_fn=cook_fn,
            serve_success_fn=serve_fn,
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(len(cook_calls), 3)
        self.assertEqual(len(serve_calls), 2)
        self.assertEqual(result["order_retry_attempts"], 2)
        self.assertEqual(result["cook_retry_attempts"], 0)
        self.assertEqual(result["serve_retry_attempts"], 0)
        self.assertEqual(result["status"], "refunded")
        self.assertFalse(result["final_result"]["completed"])

    def test_cook_fails_twice_issues_refund(self):
        llm = FakeLLM([UserIntent(intent="new_order", dish_name="pizza", quantity=1)])
        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["1 pizza"]),
            cook_success_fn=make_sequence([False, False]),
            serve_success_fn=make_sequence([True]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(result["status"], "refunded")
        self.assertEqual(result["cook_retry_attempts"], 0)
        self.assertFalse(result["final_result"]["completed"])

    def test_serve_fails_twice_when_cook_always_passes_issues_refund(self):
        llm = FakeLLM([UserIntent(intent="new_order", dish_name="pizza", quantity=1)])
        cook_calls = []

        def cook_fn():
            cook_calls.append(1)
            return True

        graph = build_graph(
            llm=llm,
            input_fn=make_inputs(["1 pizza"]),
            cook_success_fn=cook_fn,
            serve_success_fn=make_sequence([False, False]),
        )
        result = graph.invoke(create_initial_state())
        self.assertEqual(len(cook_calls), 2)
        self.assertEqual(result["status"], "refunded")
        self.assertEqual(result["cook_retry_attempts"], 1)
        self.assertEqual(result["serve_retry_attempts"], 0)
        self.assertFalse(result["final_result"]["completed"])


if __name__ == "__main__":
    unittest.main()
