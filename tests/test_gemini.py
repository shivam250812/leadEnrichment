"""The same agent loop on Gemini, with a stubbed HTTP transport."""
import asyncio
import json

import httpx

from enricher.agent import EnrichmentAgent
from enricher.config import Settings
from enricher.crawler import SiteCrawler
from enricher.llm import GeminiLLM
from enricher.pipeline import enrich_domain
from tests.test_agent import PROFILE, FakeFetcher

SETTINGS = Settings(model="gemini-3.5-flash-lite")
FETCH = {"functionCall": {"id": "c1", "name": "fetch_page", "args": {"url": "https://acme.io/story"}},
         "thoughtSignature": "sig"}


def reply(*parts: dict, finish: str = "STOP") -> httpx.Response:
    return httpx.Response(200, json={
        "candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 400,
                          "candidatesTokenCount": 60, "thoughtsTokenCount": 40}})


def failure(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": "nope"}})


def enrich(*replies: httpx.Response):
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "secret" and "secret" not in str(request.url)
        requests.append(json.loads(request.content))
        return replies[min(len(requests), len(replies)) - 1]

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            crawler = SiteCrawler(FakeFetcher(), SETTINGS)
            llm = GeminiLLM(client, "secret", SETTINGS, retry_delays=(0, 0))
            return await enrich_domain("acme.io", crawler, EnrichmentAgent(llm, crawler, SETTINGS), SETTINGS)

    return asyncio.run(go()), requests


FINAL = reply({"text": json.dumps(PROFILE)})


def test_tool_call_then_profile():
    record, requests = enrich(reply(FETCH), FINAL)
    assert record.status == "success" and record.profile.leadership[0].name == "Jane Doe"
    assert requests[1]["contents"][1]["parts"] == [FETCH]  # thoughtSignature is returned untouched
    answer = requests[1]["contents"][2]["parts"][0]["functionResponse"]
    assert answer["id"] == "c1" and "Jane Doe, CEO" in answer["response"]["result"]


def test_usage_counts_cached_and_thinking_tokens():
    usage = enrich(FINAL)[0].usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (600, 400, 100)
    assert usage.estimated_cost_usd == 0.00044


def test_busy_model_is_retried_then_reported():
    record, requests = enrich(failure(503), failure(429), FINAL)
    assert record.status == "success" and len(requests) == 3
    record, requests = enrich(failure(503))
    assert record.status == "partial" and "503" in record.error and len(requests) == 3


def test_bad_key_is_not_retried():
    record, requests = enrich(failure(400))
    assert record.status == "partial" and len(requests) == 1


def test_blocked_or_cut_off_replies_are_reported():
    blocked = httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    for response in (blocked, reply({"text": "{"}, finish="MAX_TOKENS"), reply({"text": "{bad"})):
        record, _ = enrich(response)
        assert record.status == "partial" and record.emails_found_by_crawler == ["hi@acme.io"]
