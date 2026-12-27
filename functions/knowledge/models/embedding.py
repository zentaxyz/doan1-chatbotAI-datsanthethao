"""CPU ONNX Multilingual-E5-small embedder & LlamaIndex BaseEmbedding adapter."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from llama_index.core.embeddings import BaseEmbedding
from pydantic import PrivateAttr

from ..config import (
    E5_ONNX_EXTRA,
    E5_ONNX_FILE,
    E5_ONNX_MODEL_ID,
    EMBED_BATCH_SIZE,
    EMBED_QUERY_CACHE_SIZE,
    EMBEDDING_DIM,
    MODEL_ID,
    ONNX_CACHE_DIR,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    EmbeddingError,
)

logger = logging.getLogger(__name__)


def _register_e5_onnx() -> None:
    if any(m["model"] == E5_ONNX_MODEL_ID for m in TextEmbedding.list_supported_models()):
        return
    TextEmbedding.add_custom_model(
        model=E5_ONNX_MODEL_ID,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=MODEL_ID),
        dim=EMBEDDING_DIM,
        model_file=E5_ONNX_FILE,
        description="Multilingual E5-small INT8 ONNX (384 dim, CPU)",
        additional_files=E5_ONNX_EXTRA,
    )


class E5LlamaEmbedding(BaseEmbedding):
    """LlamaIndex ``BaseEmbedding`` backed by CPU ONNX ``intfloat/multilingual-e5-small``."""

    query_instruction: str = QUERY_PREFIX
    text_instruction: str = PASSAGE_PREFIX
    _embedder: E5Embedder = PrivateAttr()

    def __init__(self, embedder: E5Embedder, **kwargs: Any) -> None:
        super().__init__(model_name=MODEL_ID, embed_batch_size=EMBED_BATCH_SIZE, **kwargs)
        self._embedder = embedder

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.embed_query(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embedder.embed_query(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed_passages([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_passages(texts)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed_passages([text])[0]

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_passages(texts)


class E5Embedder:
    """CPU ONNX wrapper for ``intfloat/multilingual-e5-small`` (384 dim, L2-normalized)."""

    def __init__(
        self, cache_dir: str | Path | None = None, threads: int | None = None
    ) -> None:
        self.device = "cpu"
        target_cache = str(Path(cache_dir) if cache_dir is not None else ONNX_CACHE_DIR)
        started = time.perf_counter()
        try:
            _register_e5_onnx()
            self._backend = TextEmbedding(
                model_name=E5_ONNX_MODEL_ID,
                cache_dir=target_cache,
                threads=threads,
                providers=["CPUExecutionProvider"],
            )
            probe = next(self._backend.embed([f"{QUERY_PREFIX}probe"]))
        except Exception as exc:
            raise EmbeddingError(f"Cannot load ONNX embedding model: {exc}") from exc

        self.dimension = int(len(probe))
        if self.dimension != EMBEDDING_DIM:
            raise EmbeddingError(f"Expected {EMBEDDING_DIM}-dim, got {self.dimension}")
        self._tokenizer = getattr(getattr(self._backend, "model", None), "tokenizer", None)
        cache_size = max(0, int(EMBED_QUERY_CACHE_SIZE))
        self._embed_query_cached = (
            lru_cache(maxsize=cache_size)(self._compute_query_embedding)
            if cache_size > 0
            else self._compute_query_embedding
        )
        self.embed_model = E5LlamaEmbedding(self)
        logger.info(
            "ONNX E5 ready (dim=%d, cpu) in %.2fs",
            self.dimension,
            time.perf_counter() - started,
        )

    def count_tokens(self, text: str) -> int:
        if self._tokenizer is not None and hasattr(self._tokenizer, "encode"):
            return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return len(text.split()) * 2

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [f"{PASSAGE_PREFIX}{t}" for t in texts]
        return [
            vec.tolist()
            for vec in self._backend.embed(prefixed, batch_size=EMBED_BATCH_SIZE)
        ]

    def _compute_query_embedding(self, query: str) -> tuple[float, ...]:
        return tuple(
            next(self._backend.embed([f"{QUERY_PREFIX}{query}"], batch_size=1)).tolist()
        )

    def embed_query(self, query: str) -> list[float]:
        return list(self._embed_query_cached(query))

    def clear_query_cache(self) -> None:
        clear_fn = getattr(self._embed_query_cached, "cache_clear", None)
        if callable(clear_fn):
            clear_fn()


_embedder: E5Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> E5Embedder:
    """Process-wide ``E5Embedder`` singleton (thread-safe, ONNX CPU)."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = E5Embedder()
    return _embedder


def get_embed_model() -> BaseEmbedding:
    """Return the shared LlamaIndex ``BaseEmbedding`` instance."""
    return get_embedder().embed_model
