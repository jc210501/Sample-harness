"""Model providers. The loop speaks one message format; adapters translate it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import anthropic
import groq

DEFAULT_PROVIDER = "groq"
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "anthropic": "claude-opus-5-5",
}

_BAD_TOOL_CALL_RETRIES = 2


def make_client(provider: str):
    if provider == "groq":
        return GroqAdapter(groq.Groq())  # reads GROQ_API_KEY
    if provider == "anthropic":
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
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
