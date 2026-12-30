"""Token accounting."""
from __future__ import annotations

from typing import Any

from .models import Usage

# USD per million tokens: input, cache write (5 min), cache read, output.
# Checked December 2026: https://platform.claude.com/docs/en/about-claude/pricing
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
    "claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00),
}


def add_usage(total: Usage, response_usage: Any) -> None:
    """Add one API response's usage to the running total and refresh the cost estimate."""
    total.llm_calls += 1
    total.input_tokens += response_usage.input_tokens
    total.cache_write_tokens += response_usage.cache_creation_input_tokens or 0
    total.cache_read_tokens += response_usage.cache_read_input_tokens or 0
    total.output_tokens += response_usage.output_tokens
    prices = PRICES.get(total.model)
    if prices:
        counts = (total.input_tokens, total.cache_write_tokens, total.cache_read_tokens, total.output_tokens)
        total.estimated_cost_usd = round(sum(n * p for n, p in zip(counts, prices)) / 1_000_000, 5)
