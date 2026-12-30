"""LLM providers. Each one turns its own API into the same small Reply, so the agent loop is provider-neutral."""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import anthropic
import httpx

from .config import Settings
from .costs import add_usage
from .models import CompanyProfile, Usage

log = logging.getLogger(__name__)

_MAX_OUTPUT_TOKENS = 16_000


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    call: ToolCall
    text: str
    failed: bool


@dataclass
class Reply:
    """`kind` is what the agent should do next; `message` is the provider's own turn, to be sent back unchanged."""

    kind: Literal["tools", "final", "invalid", "stopped"]
    message: Any = None
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    reason: str = ""


class LLM(Protocol):
    def user_message(self, text: str) -> dict[str, Any]: ...

    def tool_message(self, results: list[ToolResult]) -> dict[str, Any]: ...

    async def send(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                   usage: Usage) -> Reply: ...


class AnthropicLLM:
    def __init__(self, client: anthropic.AsyncAnthropic, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def tool_message(self, results: list[ToolResult]) -> dict[str, Any]:
        return {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r.call.id, "content": r.text, "is_error": r.failed}
            for r in results
        ]}

    async def send(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                   usage: Usage) -> Reply:
        try:
            response = await self._client.messages.create(
                model=self._settings.model,
                max_tokens=_MAX_OUTPUT_TOKENS,
                system=system,
                messages=messages,
                tools=[{**tool, "strict": True} for tool in tools],
                cache_control={"type": "ephemeral"},  # later turns re-read the pages at the cached price
                output_config={
                    "effort": self._settings.effort,
                    "format": {"type": "json_schema", "schema": anthropic.transform_schema(CompanyProfile)},
                },
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("LLM rejected the API key") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("LLM rate limit still hit after retries") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"LLM error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("could not reach the LLM") from exc

        used = response.usage
        add_usage(usage, fresh_input=used.input_tokens, output=used.output_tokens,
                  cache_write=used.cache_creation_input_tokens or 0, cache_read=used.cache_read_input_tokens or 0)
        message = {"role": "assistant", "content": response.content}
        if response.stop_reason == "tool_use":
            calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
            return Reply("tools", message, calls=calls)
        if response.stop_reason == "end_turn":
            text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
            return Reply("final", message, text=text)
        if response.stop_reason == "schema_enforcement_failed":
            return Reply("invalid", reason=response.stop_reason)
        return Reply("stopped", reason=str(response.stop_reason))


class GeminiLLM:
    """Gemini over REST (generateContent). The free tier is often busy, so 429 and 5xx are retried patiently."""

    _URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    _RETRYABLE = {429, 500, 502, 503, 504}
    _THINKING = {"low": "low", "medium": "medium"}  # anything stronger maps to "high"

    def __init__(self, client: httpx.AsyncClient, api_key: str, settings: Settings,
                 retry_delays: tuple[float, ...] = (3, 8, 20, 40)) -> None:
        self._client = client
        self._api_key = api_key
        self._settings = settings
        self._retry_delays = retry_delays

    def user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "parts": [{"text": text}]}

    def tool_message(self, results: list[ToolResult]) -> dict[str, Any]:
        parts = []
        for r in results:
            answer: dict[str, Any] = {"name": r.call.name, "response": {"error" if r.failed else "result": r.text}}
            if r.call.id:
                answer["id"] = r.call.id
            parts.append({"functionResponse": answer})
        return {"role": "user", "parts": parts}

    async def send(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                   usage: Usage) -> Reply:
        data = await self._post({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": messages,
            "tools": [{"functionDeclarations": [
                {"name": t["name"], "description": t["description"], "parametersJsonSchema": t["input_schema"]}
                for t in tools
            ]}],
            "generationConfig": {
                "maxOutputTokens": _MAX_OUTPUT_TOKENS,
                "responseMimeType": "application/json",
                "responseJsonSchema": CompanyProfile.model_json_schema(),
                "thinkingConfig": {"thinkingLevel": self._THINKING.get(self._settings.effort, "high")},
            },
        })
        used = data.get("usageMetadata", {})
        cached = used.get("cachedContentTokenCount", 0)
        add_usage(usage, fresh_input=used.get("promptTokenCount", 0) - cached, cache_read=cached,
                  output=used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0))

        if not data.get("candidates"):
            return Reply("stopped", reason=data.get("promptFeedback", {}).get("blockReason", "empty response"))
        candidate = data["candidates"][0]
        reason = candidate.get("finishReason", "unknown")
        if reason.startswith("MALFORMED"):
            return Reply("invalid", reason=reason)
        if reason != "STOP":
            return Reply("stopped", reason=reason)
        # Sent back as received: Gemini rejects function calls whose thoughtSignature is missing.
        message = candidate.get("content", {})
        parts = message.get("parts", [])
        calls = [ToolCall(c.get("id"), c["name"], c.get("args", {}))
                 for c in (p["functionCall"] for p in parts if "functionCall" in p)]
        if calls:
            return Reply("tools", message, calls=calls)
        return Reply("final", message, text="".join(p.get("text", "") for p in parts if not p.get("thought")))

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        url = self._URL.format(model=self._settings.model)
        problem = ""
        for delay in (*self._retry_delays, None):
            try:
                response = await self._client.post(url, json=body, headers={"x-goog-api-key": self._api_key})
                if response.status_code == 200:
                    return response.json()
                problem = f"LLM error {response.status_code}: {self._error_message(response)}"
                if response.status_code not in self._RETRYABLE:
                    raise LLMError(problem)
            except httpx.HTTPError as exc:
                problem = f"could not reach the LLM ({type(exc).__name__})"
            except ValueError as exc:
                raise LLMError("LLM returned a response that is not JSON") from exc
            if delay is not None:
                log.info("%s; retrying in %gs", problem, delay)
                await asyncio.sleep(delay)
        raise LLMError(f"{problem} (after retries)")

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            return str(response.json()["error"]["message"]).splitlines()[0]
        except (ValueError, KeyError, TypeError, IndexError):
            return "no details"


def key_variable(model: str) -> str:
    """Name of the environment variable that holds the API key for this model."""
    return "GEMINI_API_KEY" if model.startswith("gemini") else "ANTHROPIC_API_KEY"


def create_llm(settings: Settings) -> LLM:
    if settings.model.startswith("gemini"):
        return GeminiLLM(httpx.AsyncClient(timeout=90), os.environ["GEMINI_API_KEY"], settings)
    return AnthropicLLM(anthropic.AsyncAnthropic(), settings)
