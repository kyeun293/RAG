"""Upstage API wrappers: chat (with a per-question call budget) and embeddings.

API key lookup: UPSTAGE_API_KEY env var -> ewha_only_final/.env -> base_taein/.env
(.env files are git-ignored; never commit a key).
"""
import json
import os
import random
import re
import threading
import time

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

import config

_client = None
_lock = threading.Lock()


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


def chat(messages, budget, max_tokens=config.MAX_TOKENS, json_mode=False,
         reasoning_effort=None):
    """One Solar Mini 4 call, counted in `budget`."""
    assert max_tokens <= 4096, "assignment limit: max_tokens <= 4096"
    budget.take()
    kwargs = dict(model=config.CHAT_MODEL, messages=messages,
                  temperature=config.TEMPERATURE, max_tokens=max_tokens,
                  reasoning_effort=reasoning_effort or config.REASONING_EFFORT)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    # Rate limits (429) and dropped connections are retried with a longer backoff; a
    # retried request is the same single LLM invocation, so it is counted once.
    for attempt in range(6):
        try:
            response = get_client().chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt == 5:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def parse_json(text):
    """Lenient JSON extraction from model output (handles ```json fences)."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0), strict=False)
            except json.JSONDecodeError:
                return None
    return None


def embed(texts, model, batch_size=32):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = [t[:12000] or " " for t in texts[start:start + batch_size]]
        response = get_client().embeddings.create(
            model=model, input=batch, encoding_format="float")
        vectors.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
    return vectors
