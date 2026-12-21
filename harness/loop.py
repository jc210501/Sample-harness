"""The agent loop: model -> tool calls -> broker -> results -> model, until done."""

from __future__ import annotations

from .agents import Profile
from .broker import DECLINED, Broker

MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def run_turn(client, broker: Broker, profile: Profile, messages: list, use_fallbacks: bool = True) -> str:
    """Run one user turn to completion. Appends to `messages` in place."""
    # The model only SEES granted tools. Sorted so the request prefix stays stable.
    tools = [broker.registry.get(cid).to_api_tool() for cid in sorted(profile.capabilities)]

    request = {
        "model": profile.model,
        "max_tokens": MAX_TOKENS,
        "system": profile.system,
        "tools": tools,
    }
    if use_fallbacks:
        # If Claude declines a request, the API re-runs it on a fallback model in the same call.
        request.update(betas=[FALLBACK_BETA], fallbacks="default")

    for _ in range(profile.max_turns):
        response = client.beta.messages.create(messages=messages, **request)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason != "tool_use":
            text = "".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason in ("refusal", "max_tokens"):
                text += f"\n[stopped: {response.stop_reason}]"
            return text

        results = []
        declined = None
        for block in response.content:
            if block.type == "tool_use":
                if declined:  # every call still needs a result, but don't run or ask about the rest
                    output, is_error = "Skipped: the user declined an earlier action.", True
                else:
                    output, is_error = broker.invoke(profile, block.name, block.input)
                    if is_error and output == DECLINED:
                        declined = block.name
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error}
                )
        messages.append({"role": "user", "content": results})  # all results in ONE message
        if declined:  # hand control back to the user; otherwise the model may just ask again
            return f"[stopped: you declined {declined} - tell me what to do instead]"

    return f"[stopped: reached max_turns={profile.max_turns}]"
