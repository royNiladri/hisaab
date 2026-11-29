"""Model factory + the guarded call that enforces the privacy boundary.

`invoke_guarded` is the ONLY function allowed to call the cloud model.
Every cloud call passes through EgressGuard first, and on a violation it fails
CLOSED: the same step reruns on the local model, and the trace records why.
(Fail-open would be "log a warning and send anyway", which is how leaks ship.)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from hisaab.config import Settings
from hisaab.privacy.egress import EgressGuard, PrivacyViolation


def cloud_model(s: Settings) -> BaseChatModel:
    if s.cloud_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Claude Haiku 5.5 docs: omit temperature/top_p/top_k (sampling params are removed).
        return ChatAnthropic(model=s.cloud_model, max_tokens=2048)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=s.cloud_model, temperature=0)


def local_model(s: Settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    # reasoning=True keeps thinking in additional_kwargs, apart from the answer. Left unset,
    # qwen3.5 returned empty final answers; with False it picked wrong tool args or skipped
    # tools. (The categorizer uses False: it has a JSON schema and no tools.)
    return ChatOllama(
        model=s.local_model, base_url=s.ollama_base_url, temperature=0, reasoning=True, num_ctx=8192
    )


def _for_local(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Claude replies carry provider-specific content blocks (thinking, tool_use) that
    ChatOllama rejects. Without this, the fail-closed fallback crashes mid-conversation."""
    return [
        AIMessage(content=str(m.text), tool_calls=m.tool_calls, id=m.id)
        if isinstance(m, AIMessage) and not isinstance(m.content, str)
        else m
        for m in messages
    ]


def _content_text(content: Any) -> str:
    """Flatten message content to the text that actually leaves the machine.
    Includes text, thinking text and tool inputs. Skips opaque fields such as thinking
    `signature`, which is base64 noise that would only produce false positives."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for b in content or []:
        if isinstance(b, str):
            parts.append(b)
        elif isinstance(b, dict):
            kind = b.get("type")
            if kind == "text":
                parts.append(b.get("text", ""))
            elif kind in ("thinking", "reasoning"):
                parts.append(b.get("thinking") or b.get("reasoning") or "")
            elif kind in ("tool_use", "tool_call"):
                parts.append(json.dumps(b.get("input") or b.get("args") or {}, default=str))
            elif kind != "redacted_thinking":
                parts.append(json.dumps({k: v for k, v in b.items() if k != "signature"}, default=str))
    return "\n".join(parts)


def outbound_payload(messages: Sequence[BaseMessage]) -> str:
    """Exactly the text that would leave the machine: message contents + tool-call args."""
    parts: list[str] = []
    for m in messages:
        parts.append(_content_text(m.content))
        for tc in getattr(m, "tool_calls", None) or []:
            parts.append(json.dumps(tc.get("args", {}), default=str))
    return "\n".join(parts)


def _annotate_span(**attrs: Any) -> None:
    """Put privacy decisions on the current MLflow span (no-op if tracing is off)."""
    try:
        import mlflow

        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attributes({f"privacy.{k}": v for k, v in attrs.items()})
    except Exception:  # observability must never break the request path
        pass


def invoke_guarded(
    messages: Sequence[BaseMessage], tools: list, settings: Settings, guard: EgressGuard
) -> tuple[AIMessage, str]:
    """Returns (response, route) where route is cloud | local | local_fallback."""
    if settings.privacy_mode == "local_only":
        _annotate_span(route="local")
        return local_model(settings).bind_tools(tools).invoke(_for_local(messages)), "local"
    try:
        guard.assert_clean(outbound_payload(messages))
    except PrivacyViolation as v:
        _annotate_span(route="local_fallback", findings=json.dumps([f.kind for f in v.findings]))
        return local_model(settings).bind_tools(tools).invoke(_for_local(messages)), "local_fallback"
    _annotate_span(route="cloud")
    return cloud_model(settings).bind_tools(tools).invoke(list(messages)), "cloud"
