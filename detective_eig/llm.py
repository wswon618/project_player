"""OpenAI-compatible chat client for a local vLLM server (spec 15, 16.5).

Every call is appended to a JSONL audit log with role, prompt, raw reply,
finish reason and token usage. Failures are classified so the runner can
separate system failures (context overflow, truncation, API errors) from
reasoning failures.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol


class LLMSystemError(RuntimeError):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind  # context_overflow | output_truncated | api_error | empty_reply
        self.detail = detail


@dataclass
class LLMReply:
    text: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    json_mode: str  # json_schema | json_object | none


class ChatBackend(Protocol):
    def __call__(self, *, role: str, system: str, user: str, temperature: float,
                 max_tokens: int, json_schema: dict | None, n: int = 1) -> list[LLMReply]: ...


class VLLMClient:
    """Calls ``/v1/chat/completions``. JSON schema enforcement uses vLLM's
    ``response_format={"type": "json_schema"}``; if the server rejects it the
    client falls back to ``json_object`` once and records the downgrade."""

    def __init__(self, base_url: str, model: str, log_path: str, max_retries: int = 3,
                 timeout: float = 600.0):
        from openai import OpenAI  # local import: tests use a fake backend

        self.client = OpenAI(api_key="EMPTY", base_url=base_url, timeout=timeout)
        self.model = model
        self.log_path = log_path
        self.max_retries = max_retries
        self.schema_supported = True

    def _log(self, rec: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def __call__(self, *, role, system, user, temperature, max_tokens, json_schema=None, n=1):
        import openai

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kwargs: dict[str, Any] = dict(model=self.model, messages=messages, temperature=temperature,
                                      max_tokens=max_tokens, n=n)
        json_mode = "none"
        if json_schema is not None and self.schema_supported:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "output", "schema": json_schema}}
            json_mode = "json_schema"
        elif json_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
            json_mode = "json_object"

        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except openai.BadRequestError as e:
                msg = str(e)
                if "maximum context length" in msg or "context length" in msg.lower():
                    self._log({"role": role, "error": "context_overflow", "detail": msg[:500]})
                    raise LLMSystemError("context_overflow", msg[:500])
                if json_mode == "json_schema":  # schema rejected by the server: degrade once, recorded
                    self.schema_supported = False
                    kwargs["response_format"] = {"type": "json_object"}
                    json_mode = "json_object"
                    self._log({"role": role, "warning": "json_schema rejected; using json_object", "detail": msg[:500]})
                    continue
                last_err = msg
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                last_err = str(e)
                time.sleep(5 * (attempt + 1))
                continue
            else:
                usage = resp.usage
                replies = [LLMReply(text=c.message.content or "", finish_reason=c.finish_reason,
                                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                                    completion_tokens=getattr(usage, "completion_tokens", None),
                                    json_mode=json_mode) for c in resp.choices]
                self._log({"role": role, "temperature": temperature, "max_tokens": max_tokens,
                           "json_mode": json_mode, "n": n, "system": system, "user": user,
                           "replies": [r.text for r in replies],
                           "finish_reasons": [r.finish_reason for r in replies],
                           "prompt_tokens": replies[0].prompt_tokens if replies else None,
                           "completion_tokens": replies[0].completion_tokens if replies else None,
                           "latency_s": round(time.time() - t0, 3)})
                return replies
        self._log({"role": role, "error": "api_error", "detail": str(last_err)[:500]})
        raise LLMSystemError("api_error", str(last_err)[:500])


def single(backend: ChatBackend, **kw) -> LLMReply:
    """One completion; truncation and empty replies are system failures (spec 15)."""
    r = backend(n=1, **kw)[0]
    if r.finish_reason == "length":
        raise LLMSystemError("output_truncated", f"role={kw.get('role')}")
    if not r.text.strip():
        raise LLMSystemError("empty_reply", f"role={kw.get('role')}")
    return r


def parse_json(text: str) -> Any:
    """Strict-ish JSON parse: whole text, else the outermost {...} span. No eval()."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            return json.loads(t[i: j + 1])
        raise


class ScriptedBackend:
    """Deterministic fake backend for tests: ``responder(role, system, user) -> str``."""

    def __init__(self, responder: Callable[[str, str, str], str]):
        self.responder = responder
        self.calls: list[dict] = []

    def __call__(self, *, role, system, user, temperature, max_tokens, json_schema=None, n=1):
        self.calls.append({"role": role, "user": user, "temperature": temperature})
        return [LLMReply(text=self.responder(role, system, user), finish_reason="stop",
                         prompt_tokens=None, completion_tokens=None,
                         json_mode="none" if json_schema is None else "fake") for _ in range(n)]
