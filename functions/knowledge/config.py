"""Configuration constants, exceptions, and data structures for the RAG engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------- #
# Paths & Model Identifiers
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
ONNX_CACHE_DIR = PROJECT_ROOT / "models" / "onnx"
OCR_CACHE_DIR = PROJECT_ROOT / ".ocr_cache"
OCR_BACKEND = "ocria-nano"
OCR_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
GUIDES_IMAGE_DIR = PROJECT_ROOT / "frontend" / "guides"
GUIDES_URL_PREFIX = "/static/guides"
MAX_RESPONSE_IMAGES = 1

MODEL_ID = "intfloat/multilingual-e5-small"
E5_ONNX_MODEL_ID = "intfloat/multilingual-e5-small-int8"
E5_ONNX_FILE = "onnx/model_qint8_avx512_vnni.onnx"
E5_ONNX_EXTRA: list[str] = [
    "onnx/tokenizer.json",
    "onnx/tokenizer_config.json",
    "onnx/special_tokens_map.json",
    "onnx/config.json",
    "onnx/sentencepiece.bpe.model",
]

RERANKER_MODEL_ID = "jinaai/jina-reranker-v2-base-multilingual"
RERANKER_ONNX_MODEL_ID = "jinaai/jina-reranker-v2-base-multilingual-int8"
RERANKER_ONNX_FILE = "onnx/model_int8.onnx"

# --------------------------------------------------------------------------- #
# Chunking, Embedding, Sync & Retrieval Parameters
# --------------------------------------------------------------------------- #
EMBEDDING_DIM = 384
MODEL_MAX_TOKENS = 512
RERANK_MAX_TOKENS = 384
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

CHUNK_MAX_CHARS = 900
EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 500
DELETE_BATCH_SIZE = 1000
MANIFEST_PAGE_SIZE = 5000

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_int(name: str, default: int, *, min_value: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_value, int(raw.strip()))
    except ValueError:
        return default


DEFAULT_MIN_SCORE = 0.80
DEFAULT_RELATIVE_MARGIN = 0.045
RAG_MIN_RERANK_SCORE = _env_float("RAG_MIN_RERANK_SCORE", 0.4)
RAG_MAX_TOP_K = 3
DEFAULT_RERANK_MIN_SCORE = RAG_MIN_RERANK_SCORE
AUDIENCE_FALLBACK_SCORE = 0.50
RERANK_CANDIDATE_CAP = _env_int("RERANK_CANDIDATE_CAP", 16, min_value=4)
RERANK_BATCH_SIZE = _env_int("RERANK_BATCH_SIZE", 4, min_value=1)
RERANK_ONNX_THREADS = _env_int("RERANK_ONNX_THREADS", 4, min_value=1)
EMBED_QUERY_CACHE_SIZE = _env_int("EMBED_QUERY_CACHE_SIZE", 128, min_value=0)
MAX_SECTION_CHARS = 3500
MAX_CONTEXT_CHARS = 9000

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    **{ext: "image" for ext in sorted(OCR_EXTENSIONS)},
}
AUDIENCE_RULES: tuple[tuple[str, str], ...] = (
    ("CHỦ SÂN", "chu_san"),
    ("KHÁCH HÀNG", "khach_hang"),
)
DEFAULT_AUDIENCE = "chung"
ADMIN_AUDIENCE = "admin"
PRIVATE_KNOWLEDGE_DIR_NAME = "private_company_knowledge"
PIPELINE_VERSION = "4-onnx-e5-jina-rerank"
_EMBED_INCLUDED_KEYS: frozenset[str] = frozenset({"doc_title", "chapter", "article"})


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class KnowledgeError(Exception):
    """Base error of the knowledge engine."""


class DocumentLoadError(KnowledgeError):
    """A document could not be read or parsed."""


class EmbeddingError(KnowledgeError):
    """The embedding or reranker model cannot be loaded or is misconfigured."""


# --------------------------------------------------------------------------- #
# Data Structures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SourceFile:
    path: Path
    source: str
    source_path: str
    file_type: str
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class IndexedFile:
    file_hash: str
    size: int
    mtime_ns: int
    pipeline_version: str
    embedding_model: str
    chunk_count: int


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    duration_s: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.deleted)

    def summary(self) -> str:
        return (
            f"added={len(self.added)} updated={len(self.updated)} deleted={len(self.deleted)} "
            f"unchanged={len(self.unchanged)} skipped={len(self.skipped)} failed={len(self.failed)} "
            f"chunks_upserted={self.chunks_upserted} chunks_deleted={self.chunks_deleted} "
            f"duration={self.duration_s:.2f}s"
        )


class RetrievedChunk(TypedDict):
    content: str
    source: str
    page: int | None
    page_end: int | None
    page_label: str | None
    chunk_id: str
    distance: float
    score: float
    section: str | None
    article: str
    chapter: str
    audience: str
    source_path: str
    chunk_index: int
    image_url: str
    image_title: str
