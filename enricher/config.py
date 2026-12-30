"""Runtime settings, read from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass

GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-6"
    effort: str = "medium"
    tavily_api_key: str | None = None
    max_pages: int = 6              # pages crawled before the LLM is involved
    max_tool_calls: int = 6         # extra fetches/searches the agent may request
    max_chars_per_page: int = 12_000
    page_timeout_ms: int = 25_000
    fetch_attempts: int = 2
    domain_timeout_s: int = 420
    concurrency: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        # Gemini is picked automatically when its key is the only one set.
        only_gemini = os.getenv("GEMINI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY")
        return cls(
            model=os.getenv("LLM_MODEL") or (GEMINI_MODEL if only_gemini else cls.model),
            effort=os.getenv("LLM_EFFORT") or cls.effort,
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            max_pages=int(os.getenv("MAX_PAGES") or cls.max_pages),
        )
