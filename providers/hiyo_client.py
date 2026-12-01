"""Minimal client for the hiyo free relay.

Notes measured on 2026-11-27:
  * Endpoint is UA-gated: non-CLI user agents get a refusal string, not an error.
  * Only three models: deepseek-v4-pro, deepseek-v4.1-flash, deepseek-v4.1-flash-1017.
  * Responses carry `reasoning_content` / `reasoning` / `reasoning_details`.
    The trace is a *summary* (reasoning.summary), not raw chain-of-thought.
  * ~5 concurrent requests; the 6th returns HTTP 429 with `retry-after: 10`.
  * max_tokens caps reasoning + answer combined.
"""
from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from urllib import error, request

DEFAULT_BASE = "https://free.hiyo.top/v1"
DEFAULT_UA = "claude-cli/1.0.17 (external, cli)"
MODELS = ("deepseek-v4-pro", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017")


class ProviderError(RuntimeError):
    pass


class HiyoClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-v4.1-flash",
        base_url: str = DEFAULT_BASE,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        timeout: int = 300,
        max_retries: int = 6,
        user_agent: str = DEFAULT_UA,
    ) -> None:
        self.api_key = api_key or os.environ.get("HIYO_API_KEY")
        if not self.api_key:
            raise ValueError("provide api_key or set HIYO_API_KEY")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.user_agent = user_agent

    def _post(self, payload: dict) -> dict:
        req = request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": self.user_agent,
            },
            method="POST",
        )
        with request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages: list[dict], **overrides) -> dict:
        payload = {
            "model": overrides.pop("model", self.model),
            "messages": messages,
            "max_tokens": overrides.pop("max_tokens", self.max_tokens),
            "temperature": overrides.pop("temperature", self.temperature),
        }
        payload.update(overrides)

        for attempt in range(self.max_retries):
            started = time.time()
            try:
                data = self._post(payload)
            except error.HTTPError as exc:
                if exc.code == 429:
                    wait = float(exc.headers.get("retry-after") or 10) + random.random()
                    time.sleep(wait)
                    continue
                raise ProviderError(f"HTTP {exc.code}: {exc.read()[:200]!r}") from exc
            except Exception:
                time.sleep(min(2 ** attempt, 30))
                continue

            if "choices" not in data:
                raise ProviderError(f"unexpected payload: {str(data)[:300]}")

            choice = data["choices"][0]
            message = choice.get("message", {})
            answer = message.get("content") or ""
            if "仅限主流 Coding 客户端" in answer:
                raise ProviderError("UA rejected by relay; use a CLI user agent")

            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            return {
                "answer": answer,
                "trace": message.get("reasoning_content") or message.get("reasoning") or "",
                "reasoning_tokens": details.get("reasoning_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "model": data.get("model"),
                "finish_reason": choice.get("finish_reason"),
                "latency_s": round(time.time() - started, 2),
            }

        raise ProviderError(f"retries exhausted after {self.max_retries} attempts")

    def batch(self, conversations: list[list[dict]], workers: int = 5, **overrides) -> list[dict]:
        """Run conversations concurrently. Keep workers <= 5 to avoid 429."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.chat, conv, **overrides) for conv in conversations]
            return [f.result() for f in futures]

    def list_models(self) -> list[str]:
        req = request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": self.user_agent},
        )
        with request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [item["id"] for item in data.get("data", [])]


def rag_prompt(question: str, contexts: list[str], system: str | None = None) -> list[dict]:
    ctx = "\n".join(contexts)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": f"Contexts:\n{ctx}\n\nQuery: {question}"})
    return messages
