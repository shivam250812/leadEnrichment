import asyncio

import httpx
import pytest

from enricher.search import SearchError, search_web


def search(monkeypatch, response: httpx.Response) -> str:
    async def post(self, url, **kwargs):
        response.request = httpx.Request("POST", url)
        return response

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return asyncio.run(search_web("Jane Doe Acme LinkedIn", "key"))


def test_results_are_compact_text(monkeypatch):
    hit = {"title": "Jane Doe", "url": "https://linkedin.com/in/jane", "content": "x" * 900}
    out = search(monkeypatch, httpx.Response(200, json={"results": [hit]}))
    assert "https://linkedin.com/in/jane" in out and len(out) < 400
    assert search(monkeypatch, httpx.Response(200, json={"results": []})) == "No results."


def test_errors_become_search_error(monkeypatch):
    with pytest.raises(SearchError):
        search(monkeypatch, httpx.Response(429))
