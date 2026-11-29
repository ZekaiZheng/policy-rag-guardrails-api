from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi


class EmbedderProtocol(Protocol):
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        ...


class FastEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = list(self._model.embed(list(texts)))
        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        matrix = np.vstack(vectors).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0, np.float32(1.0), norms)
        return (matrix / safe_norms).astype(np.float32)


class FakeHashEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows: list[NDArray[np.float32]] = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            if not tokens:
                vec[0] = 1.0
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self._dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            rows.append(vec)
        return np.vstack(rows) if rows else np.empty((0, self._dim), dtype=np.float32)


@dataclass(frozen=True)
class PolicyChunk:
    policy_id: str
    title: str
    source_file: str
    content: str


@dataclass(frozen=True)
class RetrievedPolicy:
    policy_id: str
    title: str
    source_file: str
    content: str
    rrf_score: float
    bm25_rank: int
    dense_rank: int


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_policy_chunks(policies_dir: Path) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    for path in sorted(policies_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        first_line = raw.splitlines()[0].lstrip("# ").strip()
        match = re.search(r"(POL-[A-Z0-9-]+)", first_line)
        policy_id = match.group(1) if match else path.stem.upper()
        chunks.append(
            PolicyChunk(
                policy_id=policy_id,
                title=first_line,
                source_file=path.name,
                content=raw,
            )
        )
    return chunks


class HybridPolicyRetriever:
    def __init__(
        self,
        policies_dir: Path,
        embedder: EmbedderProtocol | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = load_policy_chunks(policies_dir)
        if not self.chunks:
            raise ValueError(f"No policy markdown files found in {policies_dir}")
        self.rrf_k = rrf_k
        self.embedder: EmbedderProtocol = embedder or FastEmbedder()
        corpus_tokens = [_tokenize(c.content) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus_tokens)
        self._doc_embeddings = self.embedder.embed([c.content for c in self.chunks])

    def search(self, query: str, top_k: int = 3) -> list[RetrievedPolicy]:
        if not query.strip():
            return []

        bm25_scores = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        query_vec = self.embedder.embed([query])[0]
        dense_scores = self._doc_embeddings @ query_vec
        dense_order = np.argsort(-dense_scores)
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        scored: list[tuple[int, float]] = []
        for idx in range(len(self.chunks)):
            rrf = (1.0 / (self.rrf_k + bm25_ranks[idx])) + (
                1.0 / (self.rrf_k + dense_ranks[idx])
            )
            scored.append((idx, float(rrf)))

        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedPolicy] = []
        for idx, rrf_score in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                RetrievedPolicy(
                    policy_id=chunk.policy_id,
                    title=chunk.title,
                    source_file=chunk.source_file,
                    content=chunk.content,
                    rrf_score=round(rrf_score, 6),
                    bm25_rank=bm25_ranks[idx],
                    dense_rank=dense_ranks[idx],
                )
            )
        return results
