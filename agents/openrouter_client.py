"""Thin OpenRouter client for chat completions and embeddings.

Uses the OpenAI-compatible REST endpoints directly via `requests`, so there is
no dependency on a specific SDK version. If no API key is configured the client
reports `available == False` and callers fall back to deterministic behaviour,
which lets the whole project run and render a dashboard with zero API calls.
"""
from __future__ import annotations

import time
from typing import Optional

import requests

from config import OPENROUTER_BASE_URL, SETTINGS


class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key if api_key is not None else SETTINGS.openrouter_api_key

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Optional attribution headers recommended by OpenRouter:
            "HTTP-Referer": "https://github.com/cardio-agent",
            "X-Title": "CardioAgent",
        }

    def chat(
        self,
        prompt: str,
        model: str,
        system: str = "",
        max_retries: int = 3,
        timeout: int = 60,
    ) -> str:
        """Single-turn chat completion. Returns the assistant text."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            # Ask providers not to retain data where they honour it (best-effort).
            "provider": {"data_collection": "deny"},
        }

        for attempt in range(max_retries):
            resp = requests.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=timeout,
            )
            if resp.status_code == 429:  # free-tier rate limit
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        raise RuntimeError("OpenRouter rate limit not cleared after retries")

    def embed(self, texts: list[str], model: Optional[str] = None, timeout: int = 60) -> list[list[float]]:
        """Return one embedding vector per input text."""
        payload = {"model": model or SETTINGS.embedding_model, "input": texts}
        resp = requests.post(
            f"{OPENROUTER_BASE_URL}/embeddings",
            headers=self._headers(),
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        # Preserve input order.
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
