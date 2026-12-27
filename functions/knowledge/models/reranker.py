"""CPU ONNX INT8 cross-encoder reranker (``jinaai/jina-reranker-v2-base-multilingual``)."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from fastembed.common.model_description import ModelSource
from fastembed.rerank.cross_encoder import TextCrossEncoder

from ..config import (
    ONNX_CACHE_DIR,
    RERANK_BATCH_SIZE,
    RERANK_MAX_TOKENS,
    RERANK_ONNX_THREADS,
    RERANKER_MODEL_ID,
    RERANKER_ONNX_FILE,
    RERANKER_ONNX_MODEL_ID,
    EmbeddingError,
)

logger = logging.getLogger(__name__)


def _register_jina_onnx() -> None:
    if any(
        m["model"] == RERANKER_ONNX_MODEL_ID
        for m in TextCrossEncoder.list_supported_models()
    ):
        return
    TextCrossEncoder.add_custom_model(
        model=RERANKER_ONNX_MODEL_ID,
        sources=ModelSource(hf=RERANKER_MODEL_ID),
        model_file=RERANKER_ONNX_FILE,
        description="Jina Reranker v2 Base Multilingual INT8 ONNX (CPU)",
    )


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-min(logit, 60.0)))
    exp_x = math.exp(max(logit, -60.0))
    return exp_x / (1.0 + exp_x)


class JinaReranker:
    """CPU ONNX INT8 cross-encoder reranker (``jinaai/jina-reranker-v2-base-multilingual``)."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        max_length: int = RERANK_MAX_TOKENS,
        threads: int | None = RERANK_ONNX_THREADS,
    ) -> None:
        self.device = "cpu"
        self.max_length = max_length
        self.threads = threads
        target_cache = str(Path(cache_dir) if cache_dir is not None else ONNX_CACHE_DIR)
        started = time.perf_counter()
        try:
            _register_jina_onnx()
            self._backend = TextCrossEncoder(
                model_name=RERANKER_ONNX_MODEL_ID,
                cache_dir=target_cache,
                threads=threads,
                providers=["CPUExecutionProvider"],
            )
            tok = getattr(getattr(self._backend, "model", None), "tokenizer", None)
            if tok is not None and hasattr(tok, "enable_truncation"):
                tok.enable_truncation(max_length=max_length)
        except Exception as exc:
            raise EmbeddingError(f"Cannot load ONNX reranker: {exc}") from exc
        logger.info(
            "ONNX Jina reranker ready (max_len=%d, threads=%s, cpu) in %.2fs",
            max_length,
            threads,
            time.perf_counter() - started,
        )

    def score_pairs(
        self, query: str, texts: Sequence[str], *, batch_size: int = RERANK_BATCH_SIZE
    ) -> list[float]:
        if not texts:
            return []
        logits = self._backend.rerank(query, list(texts), batch_size=batch_size)
        return [_sigmoid(float(x)) for x in logits]


_reranker: JinaReranker | None = None
_reranker_lock = threading.Lock()


def get_reranker() -> JinaReranker:
    """Process-wide ``JinaReranker`` singleton (thread-safe, ONNX INT8 CPU)."""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                _reranker = JinaReranker()
    return _reranker
