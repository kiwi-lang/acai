"""LLM client interface and shared helpers.

All agents talk to models through the :class:`LLM` interface.  Each
backend adapter (vLLM, OpenAI, Anthropic, ...) implements this.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Generator

import requests

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stream event types — yielded by LLM.stream()
# ---------------------------------------------------------------------------

@dataclass
class StreamEvent:
    """Base class for events yielded by ``LLM.stream()``."""

@dataclass
class ContentToken(StreamEvent):
    text: str

@dataclass
class ReasoningToken(StreamEvent):
    """A token from the model's reasoning/thinking chain."""
    text: str

@dataclass
class ToolCallDelta(StreamEvent):
    """A single incremental chunk for one tool call from the LLM."""
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None

@dataclass
class StreamDone(StreamEvent):
    """Signals the end of the LLM stream.

    ``finish_reason`` is the provider's, normalized to OpenAI's names:
    ``"length"`` means the reply was cut by the output-token limit.
    """
    finish_reason: str = ""
    #: the provider's token usage of the call (``stream_options.include_usage``):
    #: ``prompt_tokens``, ``completion_tokens``, ``cached_tokens`` (the prompt
    #: tokens served from the prefix cache; absent when the server does not say)
    usage: dict = field(default_factory=dict)


def usage_of(raw: Any) -> dict:
    """The token counts of an OpenAI-format ``usage`` object."""
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for key in ("prompt_tokens", "completion_tokens"):
        if isinstance(raw.get(key), int):
            out[key] = raw[key]
    details = raw.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        out["cached_tokens"] = details["cached_tokens"]
    return out


# ---------------------------------------------------------------------------
# LLM client interface
# ---------------------------------------------------------------------------

#: Keys stored on chat messages for the UI only; never sent to a model.
UI_ONLY_KEYS = ("audit_id", "feedback", "steered")


def strip_ui_keys(messages: list[dict]) -> list[dict]:
    """Drop UI-only keys (see :data:`UI_ONLY_KEYS`) from chat messages."""
    return [
        {k: v for k, v in m.items() if k not in UI_ONLY_KEYS}
        if isinstance(m, dict) and any(k in m for k in UI_ONLY_KEYS) else m
        for m in messages
    ]

class LLM:
    """Base class — each provider adapter implements this."""

    def complete(self, messages: list[dict], **kwargs) -> str:
        raise NotImplementedError

    def complete_raw(self, messages: list[dict], tools: list[dict] | None = None,
                     **kwargs) -> dict:
        """Return the full assistant message dict (may contain tool_calls)."""
        raise NotImplementedError

    def stream(self, messages: list[dict], **kwargs) -> Generator[StreamEvent, None, None]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Helpers shared across OpenAI-protocol adapters
# ---------------------------------------------------------------------------

def _strip_endpoint(endpoint: str) -> str:
    """Normalise an endpoint to a bare origin (no /v1/... suffix)."""
    ep = endpoint.rstrip("/")
    if ep.endswith("/v1/chat/completions"):
        ep = ep[: -len("/v1/chat/completions")]
    elif ep.endswith("/v1"):
        ep = ep[: -len("/v1")]
    return ep


class LLMRequestError(RuntimeError):
    """Raised when an LLM API returns an error response.

    Carries a human-readable message that includes the status code
    and the provider's error body so callers can surface it directly.
    """


def _error_or_raise(resp: requests.Response) -> None:
    """Log the response body on error, then raise :class:`LLMRequestError`."""
    if resp.ok:
        return
    try:
        body = resp.json()
    except Exception:
        body = resp.text[:2000]
    log.error("LLM request failed  status=%s  body=%s", resp.status_code, body)
    if isinstance(body, dict):
        detail = body.get("error", {})
        if isinstance(detail, dict):
            msg = detail.get("message", str(body))
        else:
            msg = str(detail) or str(body)
    else:
        msg = str(body)
    raise LLMRequestError(f"Failed: {resp.status_code} — {msg}")


_RETRY_STATUSES = frozenset({429, 502, 503, 504})


def post_with_retry(
    url: str,
    *,
    attempts: int | None = None,
    backoff: float | None = None,
    **kwargs,
) -> requests.Response:
    """``requests.post`` with retry on transient failures.

    Retries connection errors, timeouts and HTTP 429/502/503/504 with
    exponential backoff (honouring ``Retry-After`` when present).  Only the
    request itself is retried: once a response is returned (including a
    streaming one) the caller owns it.  Non-transient errors are returned
    as-is so :func:`_error_or_raise` can surface the provider's body.

    Defaults come from ``ACAI_LLM_RETRY_ATTEMPTS`` (3) and
    ``ACAI_LLM_RETRY_BACKOFF`` (1.0 s).
    """
    if attempts is None:
        attempts = int(os.environ.get("ACAI_LLM_RETRY_ATTEMPTS", "3"))
    if backoff is None:
        backoff = float(os.environ.get("ACAI_LLM_RETRY_BACKOFF", "1.0"))
    attempts = max(1, attempts)

    for attempt in range(attempts):
        last = attempt == attempts - 1
        try:
            resp = requests.post(url, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if last:
                raise LLMRequestError(f"Failed: {type(exc).__name__} — {exc}") from exc
            delay = backoff * (2 ** attempt)
            log.warning("LLM request error (%s), retry %d/%d in %.1fs",
                        type(exc).__name__, attempt + 1, attempts - 1, delay)
            time.sleep(delay)
            continue

        if resp.status_code in _RETRY_STATUSES and not last:
            delay = backoff * (2 ** attempt)
            headers = getattr(resp, "headers", None) or {}
            try:
                retry_after = float(headers.get("Retry-After", ""))
                delay = max(delay, min(retry_after, 60.0))
            except (TypeError, ValueError, AttributeError):
                pass
            log.warning("LLM request status %s, retry %d/%d in %.1fs",
                        resp.status_code, attempt + 1, attempts - 1, delay)
            try:
                resp.close()
            except Exception:
                pass
            time.sleep(delay)
            continue
        return resp
    raise AssertionError("unreachable")  # pragma: no cover


def _parse_openai_sse(
    resp: requests.Response,
    *,
    split_reasoning: bool | None = True,
) -> Generator[StreamEvent, None, None]:
    """Parse an OpenAI-format SSE stream into :class:`StreamEvent` objects.

    vLLM with ``--reasoning-parser`` (e.g. Qwen3) may put plain assistant text in
    ``delta.reasoning`` / ``reasoning_content`` while leaving ``content`` empty.
    When *split_reasoning* is false (native thinking disabled), those fields are
    treated as normal completion text so the UI does not label the whole reply
    as "Reasoning".

    ``None`` (the request left thinking to the model's default): reasoning is
    split off, as models that think by default (Qwen4) put their chain of thought
    there; if the stream ends with reasoning only (no content, no tool call), that
    text is yielded again as content, so a parser that filed the answer under
    reasoning still gives a reply.
    """
    auto = split_reasoning is None
    if auto:
        split_reasoning = True
    reasoning_text: list[str] = []
    saw_content = saw_tools = False
    finish_reason = ""
    usage: dict = {}
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data_str = line[6:]
        if data_str.strip() == "[DONE]":
            break
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if data.get("error"):
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise LLMRequestError(f"OpenAI stream error: {msg}")
        if data.get("usage"):
            # the last chunk (choices: []) with stream_options.include_usage
            usage = usage_of(data["usage"]) or usage

        try:
            choice = data.get("choices", [{}])[0]
            delta = choice.get("delta", {}) or {}
        except (IndexError, AttributeError):
            continue
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])

        reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
        content = delta.get("content") or ""

        if split_reasoning:
            if reasoning:
                if auto:
                    reasoning_text.append(reasoning)
                yield ReasoningToken(text=reasoning)
            if content:
                saw_content = True
                yield ContentToken(text=content)
        else:
            if reasoning:
                yield ContentToken(text=reasoning)
            if content:
                yield ContentToken(text=content)

        for tc in delta.get("tool_calls", []):
            saw_tools = True
            yield ToolCallDelta(
                index=tc.get("index", 0),
                id=tc.get("id"),
                name=tc.get("function", {}).get("name"),
                arguments=tc.get("function", {}).get("arguments"),
            )

    if auto and reasoning_text and not saw_content and not saw_tools:
        yield ContentToken(text="".join(reasoning_text))
    yield StreamDone(finish_reason=finish_reason, usage=usage)
