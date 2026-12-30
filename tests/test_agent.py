"""The LLM loop and pipeline, run through the real Anthropic SDK with a stubbed HTTP transport."""
import asyncio
import json

import anthropic
import httpx2

from enricher.agent import EnrichmentAgent
from enricher.browser import FetchError, RawPage
from enricher.config import Settings
from enricher.crawler import SiteCrawler
from enricher.llm import AnthropicLLM
from enricher.pipeline import enrich_domain, run

PROFILE = {"company_overview": "Acme makes APIs. It is big.", "target_audience": "Developers",
           "contact_emails": ["hi@acme.io"], "confidence_score": 0.9,
           "leadership": [{"name": "Jane Doe", "title": "CEO", "linkedin_url": None}]}
SITE = {"https://acme.io": '<h1>Acme</h1><a href="/customers">c</a> hi@acme.io',
        "https://acme.io/story": "<p>Jane Doe, CEO</p>"}


class FakeFetcher:
    async def fetch(self, url: str) -> RawPage:
        if url not in SITE:
            raise FetchError("HTTP 404")
        return RawPage(url, SITE[url])


def text(payload) -> dict:
    return {"type": "text", "text": payload if isinstance(payload, str) else json.dumps(payload)}


def tool(url: str, id: str = "toolu_1") -> dict:
    return {"type": "tool_use", "id": id, "name": "fetch_page", "input": {"url": url}}


def reply(stop_reason: str, *content: dict) -> httpx2.Response:
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": list(content), "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 0,
                  "cache_creation_input_tokens": 0}})


def enrich(*replies: httpx2.Response, domain: str = "acme.io", settings: Settings = Settings()):
    """Returns (record, request bodies sent to the LLM). The last reply repeats if more are needed."""
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return replies[min(len(requests), len(replies)) - 1]

    async def go():
        http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
        client = anthropic.AsyncAnthropic(api_key="test", http_client=http, max_retries=0)
        crawler = SiteCrawler(FakeFetcher(), settings)
        return await enrich_domain(domain, crawler, EnrichmentAgent(AnthropicLLM(client, settings), crawler, settings),
                                   settings)

    return asyncio.run(go()), requests


def test_agent_fetches_a_page_then_returns_a_profile():
    record, requests = enrich(reply("tool_use", tool("https://acme.io/story")), reply("end_turn", text(PROFILE)))
    assert record.status == "success" and record.error is None
    assert record.profile.leadership[0].name == "Jane Doe"
    assert "https://acme.io/story" in record.pages_used
    assert record.usage.llm_calls == 2 and record.usage.estimated_cost_usd == 0.012
    assert requests[1]["messages"][:1] == requests[0]["messages"]  # history is append-only
    assert "Jane Doe, CEO" in requests[1]["messages"][2]["content"][0]["content"]
    assert requests[0]["output_config"]["format"]["schema"]["additionalProperties"] is False


def test_person_missing_from_sources_is_removed():
    record, _ = enrich(reply("end_turn", text(PROFILE)))
    assert record.profile.leadership == []
    assert "removed unsupported person: Jane Doe" in record.warnings


def test_agent_cannot_leave_the_company_domain():
    _, requests = enrich(reply("tool_use", tool("http://169.254.169.254/latest")), reply("end_turn", text(PROFILE)))
    result = requests[1]["messages"][2]["content"][0]
    assert result["is_error"] and "Only pages on acme.io" in result["content"]


def test_endless_tool_calls_are_stopped():
    record, requests = enrich(reply("tool_use", tool("https://acme.io/nope")), settings=Settings(max_tool_calls=2))
    assert record.status == "partial" and "turn limit" in record.error
    assert len(requests) == 5


def test_schema_failure_is_retried_once():
    record, _ = enrich(reply("schema_enforcement_failed"), reply("end_turn", text(PROFILE)))
    assert record.status == "success"
    record, requests = enrich(reply("schema_enforcement_failed"))
    assert record.status == "partial" and len(requests) == 2


def test_llm_failures_keep_the_crawl_results():
    error = {"type": "error", "error": {"type": "x", "message": "no"}}
    for response in (reply("refusal"), reply("end_turn", text("{bad")), httpx2.Response(401, json=error),
                     httpx2.Response(429, json=error), httpx2.Response(500, json=error)):
        record, _ = enrich(response)
        assert record.status == "partial" and record.error
        assert record.emails_found_by_crawler == ["hi@acme.io"]


def test_one_bad_domain_does_not_affect_the_others():
    settings = Settings()
    saved = []

    async def go():
        return await run(["down.io", "%%%", "acme.io"], SiteCrawler(FakeFetcher(), settings), None, settings,
                         lambda records: saved.append(len(records)))

    records = asyncio.run(go())
    assert [r.status for r in records] == ["failed", "failed", "partial"]
    assert saved == [1, 2, 3]


def test_unexpected_exception_is_contained():
    class Broken:
        async def fetch(self, url):
            raise RuntimeError("boom")

    record = asyncio.run(enrich_domain("acme.io", SiteCrawler(Broken(), Settings()), None, Settings()))
    assert record.status == "failed" and "boom" in record.error


def test_agent_is_shown_links_the_crawler_skips_and_can_follow_them(monkeypatch):
    monkeypatch.setitem(SITE, "https://acme.io", '<h1>Acme</h1><a href="/blog">b</a><a href="/login">l</a>')
    monkeypatch.setitem(SITE, "https://acme.io/blog", '<p>Posts</p><a href="/customers">c</a><a href="/blog/series-a">A</a>')
    _, requests = enrich(reply("tool_use", tool("https://acme.io/blog")), reply("end_turn", text(PROFILE)))
    prompt = requests[0]["messages"][0]["content"]
    assert "https://acme.io/blog" in prompt and "/login" not in prompt
    result = requests[1]["messages"][2]["content"][0]["content"]
    assert "https://acme.io/blog/series-a" in result and "https://acme.io/blog\n" not in result.split("New links")[1]
