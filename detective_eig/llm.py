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


import threading
_LOG_LOCK = threading.Lock()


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
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _LOG_LOCK, open(self.log_path, "a", encoding="utf-8") as f:  # simulation calls run in threads
            f.write(line)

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


class HFClient(VLLMClient):
    """Hugging Face Inference Providers (OpenAI-compatible router) instead of a local vLLM server.

    Differences from VLLMClient, all recorded in llm_calls.jsonl:
    - ``/no_think`` is appended to the system prompt (Qwen3 soft switch; the router ignores
      ``chat_template_kwargs``), so replies contain no hidden reasoning tokens.
    - The router returns a single choice, so ``n`` samples are drawn with ``n`` separate calls.
    - Each call's billed cost (``usage.cost``) is added to a shared ledger file; the run stops with
      ``LLMSystemError("budget_exceeded")`` once the ledger reaches ``budget_usd``.
    """

    def __init__(self, model: str, log_path: str, api_key: str, ledger_path: str, budget_usd: float,
                 base_url: str = "https://router.huggingface.co/v1", max_retries: int = 6, timeout: float = 600.0):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.log_path = log_path
        self.max_retries = max_retries
        self.schema_supported = True
        self.ledger_path = ledger_path
        self.budget_usd = budget_usd

    def _ledger(self, add: float = 0.0) -> float:
        import fcntl, os
        os.makedirs(os.path.dirname(os.path.abspath(self.ledger_path)), exist_ok=True)
        with open(self.ledger_path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read().strip()
            total = float(raw) if raw else 0.0
            if add:
                total += add
                f.seek(0); f.truncate(); f.write(f"{total:.6f}")
            fcntl.flock(f, fcntl.LOCK_UN)
        return total

    def __call__(self, *, role, system, user, temperature, max_tokens, json_schema=None, n=1):
        import openai

        if self._ledger() >= self.budget_usd:
            raise LLMSystemError("budget_exceeded", f"ledger >= ${self.budget_usd}")
        messages = [{"role": "system", "content": system + " /no_think"}, {"role": "user", "content": user}]
        out: list[LLMReply] = []
        for _ in range(n):
            kwargs: dict[str, Any] = dict(model=self.model, messages=messages, temperature=temperature,
                                          max_tokens=max_tokens)
            json_mode = "none"
            if json_schema is not None and self.schema_supported:
                kwargs["response_format"] = {"type": "json_schema",
                                             "json_schema": {"name": "output", "schema": json_schema}}
                json_mode = "json_schema"
            elif json_schema is not None:
                kwargs["response_format"] = {"type": "json_object"}
                json_mode = "json_object"
            last_err, resp = None, None
            for attempt in range(self.max_retries):
                t0 = time.time()
                try:
                    resp = self.client.chat.completions.create(**kwargs)
                    break
                except openai.BadRequestError as e:
                    msg = str(e)
                    if "context length" in msg.lower() or "maximum context" in msg.lower():
                        self._log({"role": role, "error": "context_overflow", "detail": msg[:500]})
                        raise LLMSystemError("context_overflow", msg[:500])
                    if json_mode == "json_schema":
                        self.schema_supported = False
                        kwargs["response_format"] = {"type": "json_object"}
                        json_mode = "json_object"
                        self._log({"role": role, "warning": "json_schema rejected; using json_object", "detail": msg[:500]})
                        continue
                    last_err = msg
                    break
                except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError,
                        openai.RateLimitError) as e:
                    last_err = str(e)
                    time.sleep(min(60, 5 * (attempt + 1)))
                except openai.APIStatusError as e:  # 402 payment required etc.
                    last_err = str(e)
                    if e.status_code in (401, 402, 403):
                        break
                    time.sleep(5 * (attempt + 1))
            if resp is None:
                self._log({"role": role, "error": "api_error", "detail": str(last_err)[:500]})
                raise LLMSystemError("api_error", str(last_err)[:500])
            usage = resp.usage
            cost = (getattr(usage, "model_extra", None) or {}).get("cost")
            if cost:
                self._ledger(float(cost))
            c = resp.choices[0]
            r = LLMReply(text=c.message.content or "", finish_reason=c.finish_reason,
                         prompt_tokens=getattr(usage, "prompt_tokens", None),
                         completion_tokens=getattr(usage, "completion_tokens", None), json_mode=json_mode)
            out.append(r)
            self._log({"role": role, "temperature": temperature, "max_tokens": max_tokens, "json_mode": json_mode,
                       "n": n, "system": system, "user": user, "replies": [r.text], "finish_reasons": [r.finish_reason],
                       "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                       "cost_usd": cost, "latency_s": round(time.time() - t0, 3)})
        return out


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


def add_backend_args(ap) -> None:
    """CLI options shared by the offline scripts (subq_judge, qs_eval)."""
    ap.add_argument("--api", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--base_url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--served_model", default="Qwen")
    ap.add_argument("--hf_model", default="Qwen/Qwen3-32B:deepinfra")
    ap.add_argument("--budget_usd", type=float, default=5.0)
    ap.add_argument("--ledger", default="logs_detective/hf_cost_ledger.txt")


def make_backend(a, log_path: str):
    if a.api == "hf":
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN not set (env or .env)")
        return HFClient(a.hf_model, log_path, token, a.ledger, a.budget_usd)
    return VLLMClient(a.base_url, a.served_model, log_path)
