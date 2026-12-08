from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Iterable, List

import httpx


_WORD_RE = re.compile(r"[a-z0-9_]+")


class BaseEmbeddingProvider(ABC):
    """Abstraction for embedding generation so online or local embedders are swappable."""

    model_name: str = "base"
    dimensions: int = 256

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    @staticmethod
    def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
        va = list(a)
        vb = list(b)
        if not va or not vb or len(va) != len(vb):
            return 0.0
        dot = sum(x * y for x, y in zip(va, vb))
        na = math.sqrt(sum(x * x for x in va))
        nb = math.sqrt(sum(y * y for y in vb))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (na * nb)))


class LocalHashedNgramEmbedder(BaseEmbeddingProvider):
    """Zero-dependency offline embedding provider using hashed word + character trigram vectors."""

    model_name = "local-hashed-ngram-256"
    dimensions = 256

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        normalized = (text or "").lower().strip()
        if not normalized:
            return vec

        words = _WORD_RE.findall(normalized)
        for word in words:
            self._add_feature(vec, f"w:{word}", 2.0)
            if len(word) >= 3:
                for i in range(len(word) - 2):
                    self._add_feature(vec, f"g:{word[i:i+3]}", 0.7)

        for i in range(len(words) - 1):
            self._add_feature(vec, f"b:{words[i]}_{words[i+1]}", 1.5)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % self.dimensions
        sign = 1.0 if ((h >> 17) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """Optional OpenAI embedding adapter with transparent local fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        fallback: BaseEmbeddingProvider | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.dimensions = 1536
        self.fallback = fallback or LocalHashedNgramEmbedder()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            return await self.fallback.embed(texts)
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model_name, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json()
                items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
                return [item["embedding"] for item in items]
        except Exception:
            return await self.fallback.embed(texts)


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Optional Gemini embedding adapter (`gemini-embedding-001`) with local fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        fallback: BaseEmbeddingProvider | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model
        self.dimensions = 768
        self.fallback = fallback or LocalHashedNgramEmbedder()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            return await self.fallback.embed(texts)
        try:
            vectors: list[list[float]] = []
            async with httpx.AsyncClient(timeout=20.0) as client:
                for text in texts:
                    resp = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:embedContent",
                        headers={"x-goog-api-key": self.api_key},
                        json={"content": {"parts": [{"text": text}]}},
                    )
                    resp.raise_for_status()
                    values = resp.json().get("embedding", {}).get("values", [])
                    vectors.append(values)
            return vectors
        except Exception:
            return await self.fallback.embed(texts)
