"""Optional web search (Tavily), used to find LinkedIn URLs the site does not list."""
from __future__ import annotations

import httpx


class SearchError(Exception):
    pass


async def search_web(query: str, api_key: str) -> str:
    """Return search hits as compact text. Only result links and snippets are read, never LinkedIn itself."""
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"query": query, "max_results": 5},
            )
            response.raise_for_status()
            results = response.json().get("results", [])
    except (httpx.HTTPError, ValueError) as exc:
        raise SearchError(f"search failed: {type(exc).__name__}") from exc
    return "\n".join(
        f"- {hit.get('title', '')} ({hit.get('url', '')}): {str(hit.get('content', ''))[:300]}" for hit in results
    ) or "No results."
