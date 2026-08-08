"""Guideline retrieval for grounding risk flags.

Loads the small guideline corpus, embeds it via OpenRouter, and matches flags
with in-memory cosine similarity -- no vector database and no local embedding
model. If no API key is available it falls back to simple keyword overlap so
the pipeline still cites a plausible source offline.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

from agents.openrouter_client import OpenRouterClient

_GUIDELINE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")


@dataclass
class Guideline:
    id: str
    topic: str
    text: str


def load_guidelines() -> list[Guideline]:
    guidelines: list[Guideline] = []
    for path in sorted(glob.glob(os.path.join(_GUIDELINE_DIR, "*.md"))):
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        meta, _, body = raw.partition("---\n")[2].partition("\n---\n")
        gid = _meta_value(meta, "id") or os.path.basename(path)
        topic = _meta_value(meta, "topic")
        guidelines.append(Guideline(id=gid, topic=topic, text=body.strip()))
    return guidelines


def _meta_value(meta: str, key: str) -> str:
    for line in meta.splitlines():
        if line.strip().startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return ""


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class GuidelineRetriever:
    """Embeds the corpus once, then answers nearest-guideline queries."""

    def __init__(self, client: OpenRouterClient | None = None):
        self.client = client or OpenRouterClient()
        self.guidelines = load_guidelines()
        self._vectors: list[list[float]] | None = None
        self._query_cache: dict[str, list[float]] = {}  # text -> embedding
        if self.client.available and self.guidelines:
            try:
                self._vectors = self.client.embed([g.text for g in self.guidelines])
            except Exception:
                self._vectors = None  # fall back to keyword matching

    def _embed_query(self, query: str) -> list[float]:
        """Embed a query, reusing the cached vector for repeated query text.

        Risk flags come from a small fixed set, so the same query text recurs
        across the cohort. Caching by text turns O(number of flags) embedding
        calls into at most one call per distinct query, which keeps the RAG
        within free-tier rate limits without weakening semantic search.
        """
        cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        vec = self.client.embed([query])[0]
        self._query_cache[query] = vec
        return vec

    def best_match(self, query: str) -> Guideline | None:
        if not self.guidelines:
            return None
        if self._vectors is not None:
            try:
                qvec = self._embed_query(query)
                scored = [(_cosine(qvec, v), g) for v, g in zip(self._vectors, self.guidelines)]
                scored.sort(key=lambda t: t[0], reverse=True)
                return scored[0][1]
            except Exception:
                pass
        return self._keyword_match(query)

    def _keyword_match(self, query: str) -> Guideline:
        q_words = {w.lower() for w in query.replace(",", " ").split()}
        best, best_overlap = self.guidelines[0], -1
        for g in self.guidelines:
            topic_words = {w.lower() for w in g.topic.replace(",", " ").split()}
            overlap = len(q_words & topic_words)
            if overlap > best_overlap:
                best, best_overlap = g, overlap
        return best