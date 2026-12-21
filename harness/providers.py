"""Model providers. The loop speaks one message format; adapters translate it."""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import anthropic
import groq
import httpx

DEFAULT_PROVIDER = "groq"
DEFAULT_MODELS = {
    "groq": "qwen/qwen3.8-27b",
    "anthropic": "claude-opus-5-5",
    "openrouter": "prime-intellect/intellect-4:free",
}

_BAD_TOOL_CALL_RETRIES = 2
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_BUSY_WAITS = (2, 4, 8, 15, 15, 15)  # seconds before each retry; about a minute in all


class MissingCredentials(RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(provider)
        self.provider = provider


class OpenRouterError(RuntimeError):
    """A failed OpenRouter call. status_code is None if the API could not be reached."""

    def __init__(self, status_code: int | None, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def make_client(provider: str):
    if provider == "groq":
        try:
            return GroqAdapter(groq.Groq())  # reads GROQ_API_KEY
        except groq.GroqError:  # raised when the key is missing
            raise MissingCredentials(provider) from None
    if provider == "anthropic":
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise MissingCredentials(provider)
        timeout = httpx.Timeout(120, connect=10)
        return OpenRouterAdapter(httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=timeout))
    raise ValueError(f"unknown provider {provider!r}")


class GroqAdapter:
    """Makes a Groq client look like `client.beta.messages.create(...)` to the loop."""

    def __init__(self, client) -> None:
        self._client = client
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, *, model: str, max_tokens: int, system: str, tools: list, messages: list, **_anthropic_only):
        request = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "messages": to_groq_messages(system, messages),
        }
        if tools:
            request["tools"] = [to_groq_tool(t) for t in tools]
        return from_groq_response(self._complete(request))

    def _complete(self, request: dict):
        for attempt in range(_BAD_TOOL_CALL_RETRIES + 1):
            try:
                return self._client.chat.completions.create(**request)
            except groq.BadRequestError as exc:
                # Groq answers 400 when the MODEL wrote a malformed tool call; sampling again usually works.
                if attempt == _BAD_TOOL_CALL_RETRIES or "tool_use_failed" not in str(exc.body):
                    raise


class OpenRouterAdapter(GroqAdapter):
    """OpenRouter speaks Groq's format, but its free models share a pool that is often busy, so wait and retry."""

    def __init__(self, client: httpx.Client, sleep=time.sleep) -> None:
        super().__init__(client)
        self._sleep = sleep

    def _complete(self, request: dict):
        for wait in (*_BUSY_WAITS, None):
            try:
                return self._post(request)
            except OpenRouterError as exc:
                # A used-up daily allowance is also a 429, but waiting a minute won't help.
                busy = exc.status_code in (408, 429) or (exc.status_code or 0) >= 500
                if wait is None or not busy or "per-day" in exc.message:
                    raise
                print(f"[openrouter is busy ({exc.status_code}) - retrying in {wait}s]", file=sys.stderr)
                self._sleep(wait)

    def _post(self, request: dict):
        try:
            reply = self._client.post(OPENROUTER_URL, json=request)
        except httpx.TransportError as exc:
            raise OpenRouterError(None, type(exc).__name__) from None
        try:
            body = reply.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise OpenRouterError(reply.status_code if reply.is_error else 502, "the reply was not valid JSON")
        choice = (body.get("choices") or [{}])[0]
        error = body.get("error") or choice.get("error")  # an error can also arrive with HTTP status 200
        if reply.is_error or error or "message" not in choice:
            raise _openrouter_error(reply, error or {})
        message = choice["message"]
        calls = [
            SimpleNamespace(id=c["id"], function=SimpleNamespace(**{k: c["function"].get(k) for k in ("name", "arguments")}))
            for c in message.get("tool_calls") or ()
        ]
        message = SimpleNamespace(content=message.get("content"), reasoning=message.get("reasoning"), tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=choice.get("finish_reason"), message=message)])


def _openrouter_error(reply: httpx.Response, error: dict) -> OpenRouterError:
    code = error.get("code")
    status = reply.status_code if reply.is_error else code if isinstance(code, int) else 502
    detail = (error.get("metadata") or {}).get("raw")  # the provider's own words, when there are any
    return OpenRouterError(status, str(detail or error.get("message") or "no answer in the reply"))


def to_groq_tool(tool: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        },
    }


def to_groq_messages(system: str, messages: list) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            out.append(_assistant_message(content))
        elif isinstance(content, str):
            out.append({"role": "user", "content": content})
        else:  # tool results: one Groq message each; Groq has no is_error flag, so say it in the text
            out.extend(
                {
                    "role": "tool",
                    "tool_call_id": r["tool_use_id"],
                    "content": f"ERROR: {r['content']}" if r["is_error"] else r["content"],
                }
                for r in content
            )
    return out


def _assistant_message(blocks: list) -> dict:
    message: dict = {"role": "assistant", "content": "".join(b.text for b in blocks if b.type == "text")}
    reasoning = "".join(b.text for b in blocks if b.type == "reasoning")
    if reasoning:  # without its earlier reasoning the model tends to repeat the same tool call
        message["reasoning"] = reasoning
    calls = [
        {
            "id": b.id,
            "type": "function",
            # unparseable arguments are kept as a str for the broker to reject; the API needs valid JSON back
            "function": {"name": b.name, "arguments": json.dumps(b.input if isinstance(b.input, dict) else {})},
        }
        for b in blocks
        if b.type == "tool_use"
    ]
    if calls:
        message["tool_calls"] = calls
    return message


def from_groq_response(response):
    choice = response.choices[0]
    blocks = []
    if getattr(choice.message, "reasoning", None):
        blocks.append(SimpleNamespace(type="reasoning", text=choice.message.reasoning))
    if choice.message.content:
        blocks.append(SimpleNamespace(type="text", text=choice.message.content))
    if choice.finish_reason == "length":
        # A cut-off tool call must not run, nor stay in history without a result.
        return SimpleNamespace(stop_reason="max_tokens", content=blocks)
    for call in choice.message.tool_calls or ():
        blocks.append(
            SimpleNamespace(
                type="tool_use", id=call.id, name=call.function.name, input=_parse_arguments(call.function.arguments)
            )
        )
    has_calls = any(b.type == "tool_use" for b in blocks)
    return SimpleNamespace(stop_reason="tool_use" if has_calls else "end_turn", content=blocks)


def _parse_arguments(raw: str | None):
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return raw  # not an object, so the broker's schema check rejects it and the model is told
