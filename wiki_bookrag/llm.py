"""Upstage API wrappers: chat (with a per-question call budget) and embeddings.

API key lookup: UPSTAGE_API_KEY env var -> ./.env -> ../.env   (never commit a key).
`openai` is imported lazily so the offline parts (chunking, BM25, tests) work without it.
"""
import json
import os
import random
import re
import threading
import time
from collections import deque

import config

_client = None
_lock = threading.Lock()
_tls = threading.local()


def last_meta():
    """finish_reason / token usage of this thread's last chat() call (for logging)."""
    return dict(getattr(_tls, "meta", {}) or {})


def last_reasoning():
    """reasoning text of this thread's last chat() call ("" if the API returned none)."""
    return getattr(_tls, "reasoning", "") or ""


def _read_env_file(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == "UPSTAGE_API_KEY":
                return value.strip().strip('"').strip("'") or None
    return None


def api_key():
    key = (os.environ.get("UPSTAGE_API_KEY")
           or _read_env_file(os.path.join(config.HERE, ".env"))
           or _read_env_file(os.path.join(config.HERE, "..", ".env")))
    if not key:
        raise RuntimeError("No Upstage API key: set UPSTAGE_API_KEY or create .env")
    return key


def get_client():
    global _client
    with _lock:
        if _client is None:
            from openai import OpenAI
            _client = OpenAI(api_key=api_key(), base_url="https://api.upstage.ai/v1",
                             max_retries=3, timeout=180)
    return _client


class CallBudget:
    """Counts LLM calls for one question and refuses to exceed the limit."""

    def __init__(self, limit=config.MAX_LLM_CALLS_PER_QUESTION):
        self.limit, self.used = limit, 0

    def take(self):
        if self.used >= self.limit:
            raise RuntimeError(f"LLM call budget exceeded ({self.limit})")
        self.used += 1

    @property
    def left(self):
        return self.limit - self.used


class RateLimiter:
    """Sliding-window limiter on requests and (estimated) tokens, shared by all threads."""

    def __init__(self, rpm, tpm, window=60.0):
        self.rpm, self.tpm, self.window = rpm, tpm, window
        self.events, self.lock = deque(), threading.Lock()

    def acquire(self, tokens):
        """Block until the call fits in the window; returns the event so tokens can be corrected."""
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0][0] > self.window:
                    self.events.popleft()
                used = sum(e[1] for e in self.events)
                fits = ((self.rpm is None or len(self.events) < self.rpm)
                        and (self.tpm is None or used + tokens <= self.tpm or not self.events))
                if fits:
                    event = [now, tokens]
                    self.events.append(event)
                    return event
                wait = self.window - (now - self.events[0][0]) + 0.05
            time.sleep(min(max(wait, 0.05), 5.0))


def _make_limiter(rpm, tpm):
    return RateLimiter(rpm, tpm) if (rpm or tpm) else None


_chat_limiter = _make_limiter(config.RPM_LIMIT, config.TPM_LIMIT)
_embed_limiter = _make_limiter(config.EMBED_RPM_LIMIT, config.EMBED_TPM_LIMIT)


def est_tokens(text):
    return int(len(text) / 3.5) + 1          # conservative for English; real usage corrects it


def _limited(limiter, est, fn):
    """One API attempt under the limiter; the real token usage (if reported) replaces the estimate."""
    def attempt():
        event = limiter.acquire(est) if limiter else None
        response = fn()
        total = getattr(getattr(response, "usage", None), "total_tokens", None)
        if event is not None and total:
            event[1] = total
        return response
    return _with_retry(attempt)


_RETRYABLE = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")


def _with_retry(fn, attempts=6):
    """Retry transient errors (429 / network / 5xx) with exponential backoff."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:                      # noqa: BLE001
            if type(exc).__name__ not in _RETRYABLE or attempt == attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def stage_reasoning(value):
    """config.*_REASONING -> chat(reasoning=...): None = global default, "off" = omit the parameter."""
    if value is None:
        return "default"
    return None if value in ("off", "") else value


def chat(messages, budget=None, max_tokens=config.MAX_TOKENS, json_mode=False, reasoning="default"):
    """One Solar Mini 4 call. `budget` is required at query time (None = offline use).
    A retried request is the same single LLM invocation, so it is counted once."""
    assert max_tokens <= 4096, "assignment limit: max_tokens <= 4096"
    if budget is not None:
        budget.take()
    kwargs = dict(model=config.CHAT_MODEL, messages=messages,
                  temperature=config.TEMPERATURE, max_tokens=max_tokens)
    effort = config.REASONING_EFFORT if reasoning == "default" else reasoning
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    est = sum(est_tokens(m["content"]) for m in messages) + 400      # + expected output
    response = _limited(_chat_limiter, est, lambda: get_client().chat.completions.create(**kwargs))
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    msg = response.choices[0].message
    _tls.reasoning = (getattr(msg, "reasoning", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning")
                      or (getattr(msg, "model_extra", None) or {}).get("reasoning_content") or "")
    _tls.meta = {"finish_reason": getattr(response.choices[0], "finish_reason", None),
                 "completion_tokens": getattr(usage, "completion_tokens", None),
                 "reasoning_tokens": getattr(details, "reasoning_tokens", None)}
    return response.choices[0].message.content or ""


def parse_json(text):
    """Lenient JSON extraction from model output (handles ```json fences)."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def embed(texts, model, batch_size=32):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = [t[:12000] or " " for t in texts[start:start + batch_size]]
        response = _limited(_embed_limiter, sum(est_tokens(t) for t in batch), lambda: get_client().embeddings.create(
            model=model, input=batch, encoding_format="float"))
        vectors.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
    return vectors
