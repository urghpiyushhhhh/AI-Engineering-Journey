"""Day 20: Single-Agent vs Multi-Agent system comparison."""

from day20.multi_agent import ask_calc_llm, ask_manager_llm, ask_search_llm
from day20.single_agent import ask_llm

COMPLEX_TEST_QUERY = (
    "Search for the official height of the Burj Khalifa in meters and the official height "
    "of the Eiffel Tower (including its tip/antennas) in meters. "
    "Then calculate: "
    "(1) the height difference in meters between the Burj Khalifa and the Eiffel Tower, and "
    "(2) how many times taller the Burj Khalifa is than the Eiffel Tower (rounded to 2 decimal places)."
)


def _format_usage_row(label: str, prompt: int, completion: int, total: int, calls: int) -> str:
    return f"{label:<22} | {calls:>5} | {prompt:>13,} | {completion:>17,} | {total:>12,}"


def main() -> None:
    """Run both single-agent and multi-agent systems on a complex query and compare tokens."""
    query = COMPLEX_TEST_QUERY

    print("=" * 80)
    print("COMPLEX TEST QUERY")
    print("=" * 80)
    print(query)

    print("\n" + "=" * 80)
    print("1. RUNNING SINGLE-AGENT SYSTEM (max_attempts=5)")
    print("=" * 80)
    single_result = ask_llm(query, max_attempts=5, verbose=True)
    print("\n--- Single-Agent Answer ---")
    print(single_result.answer)

    print("\n" + "=" * 80)
    print("2. RUNNING MULTI-AGENT SYSTEM (Manager + SearchLLM + CalcLLM)")
    print("=" * 80)
    multi_result = ask_manager_llm(query, max_attempts=10, verbose=True)
    print("\n--- Multi-Agent Answer ---")
    print(multi_result.answer)
    print(f"\nManager notes saved to: {multi_result.notes_file}")

    print("\n" + "=" * 80)
    print("3. TOKEN USAGE COMPARISON")
    print("=" * 80)
    header = (
        f"{'Component':<22} | {'Calls':>5} | {'Prompt Tokens':>13} | "
        f"{'Completion Tokens':>17} | {'Total Tokens':>12}"
    )
    print(header)
    print("-" * len(header))

    s_u = single_result.usage
    print(_format_usage_row("Single Agent (Total)", s_u.prompt_tokens, s_u.completion_tokens, s_u.total_tokens, s_u.llm_calls))
    print("-" * len(header))

    m_mgr = multi_result.manager_usage
    m_src = multi_result.search_usage
    m_clc = multi_result.calc_usage
    m_tot = multi_result.total_usage

    print(_format_usage_row("Multi: Manager LLM", m_mgr.prompt_tokens, m_mgr.completion_tokens, m_mgr.total_tokens, m_mgr.llm_calls))
    print(_format_usage_row("Multi: Search LLM", m_src.prompt_tokens, m_src.completion_tokens, m_src.total_tokens, m_src.llm_calls))
    print(_format_usage_row("Multi: Calc LLM", m_clc.prompt_tokens, m_clc.completion_tokens, m_clc.total_tokens, m_clc.llm_calls))
    print(_format_usage_row("Multi Agent (Total)", m_tot.prompt_tokens, m_tot.completion_tokens, m_tot.total_tokens, m_tot.llm_calls))

    print("\n--- Summary ---")
    diff = m_tot.total_tokens - s_u.total_tokens
    if diff > 0:
        pct = (diff / s_u.total_tokens * 100) if s_u.total_tokens else 0.0
        print(
            f"Multi-Agent used MORE tokens by {diff:,} tokens "
            f"(+{pct:.1f}% vs Single-Agent)."
        )
    elif diff < 0:
        pct = (abs(diff) / m_tot.total_tokens * 100) if m_tot.total_tokens else 0.0
        print(
            f"Single-Agent used MORE tokens by {abs(diff):,} tokens "
            f"(+{pct:.1f}% vs Multi-Agent)."
        )
    else:
        print("Both systems used the exact same number of tokens.")


__all__ = [
    "COMPLEX_TEST_QUERY",
    "ask_calc_llm",
    "ask_llm",
    "ask_manager_llm",
    "ask_search_llm",
    "main",
]
