"""Token accounting."""
from __future__ import annotations

from .models import Usage

# USD per million tokens: input, cache write (5 min), cache read, output.
# Checked December 2026: https://platform.claude.com/docs/en/about-claude/pricing
# and https://ai.google.dev/gemini-api/docs/pricing (paid tier; Gemini's free tier costs nothing)
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
    "claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00),
    "gemini-3.5-flash-lite": (0.30, 0.30, 0.03, 2.50),
}


def add_usage(total: Usage, *, fresh_input: int, output: int, cache_write: int = 0, cache_read: int = 0) -> None:
    """Add one API response's tokens to the running total and refresh the cost estimate."""
    total.llm_calls += 1
    total.input_tokens += fresh_input
    total.cache_write_tokens += cache_write
    total.cache_read_tokens += cache_read
    total.output_tokens += output
    prices = PRICES.get(total.model)
    if prices:
        counts = (total.input_tokens, total.cache_write_tokens, total.cache_read_tokens, total.output_tokens)
        total.estimated_cost_usd = round(sum(n * p for n, p in zip(counts, prices)) / 1_000_000, 5)
