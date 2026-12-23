"""Shared ChromaDB connection, LlamaIndex VectorStore/Index/Retriever, and section cache."""

from __future__ import annotations

import math
import sys
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.vector_stores.chroma import ChromaVectorStore

from functions.chunker import strip_heading

from ..config import ADMIN_AUDIENCE, DEFAULT_AUDIENCE, MAX_SECTION_CHARS, PROJECT_ROOT
from ..models.embedding import get_embed_model

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

_T = TypeVar("_T")
SectionEntry = tuple[int, str, dict[str, Any]]


class _WeakCollectionCache(Generic[_T]):
    """Thread-safe weak-ref cache for unhashable Chroma ``Collection`` objects."""

    def __init__(self) -> None:
        self._data: dict[int, tuple[weakref.ref[Any], _T]] = {}
        self._lock = threading.Lock()

    def get(self, col: Any) -> _T | None:
        with self._lock:
            entry = self._data.get(id(col))
            if entry is not None and entry[0]() is col:
                return entry[1]
        return None

    def set(self, col: Any, value: _T) -> _T:
        key = id(col)

        def _cleanup(ref: Any, k: int = key) -> None:
            with self._lock:
                cur = self._data.get(k)
                if cur is not None and cur[0] is ref:
                    self._data.pop(k, None)

        ref = weakref.ref(col, _cleanup)
        with self._lock:
            self._data[key] = (ref, value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_vector_store_cache: _WeakCollectionCache[ChromaVectorStore] = _WeakCollectionCache()
_index_cache: _WeakCollectionCache[dict[int, tuple[BaseEmbedding, VectorStoreIndex]]] = (
    _WeakCollectionCache()
)
_section_cache: _WeakCollectionCache[
    tuple[int, dict[tuple[str, Any], list[SectionEntry]]]
] = _WeakCollectionCache()
_invalidation_hooks: list[Callable[[], None]] = []
_hooks_lock = threading.Lock()


def register_cache_invalidator(hook: Callable[[], None]) -> None:
    """Register downstream cache clearers (e.g., BM25 cache) without circular imports."""
    with _hooks_lock:
        if hook not in _invalidation_hooks:
            _invalidation_hooks.append(hook)


def invalidate_vector_caches() -> None:
    """Clear section cache and all registered downstream retrieval caches."""
    _section_cache.clear()
    with _hooks_lock:
        hooks = list(_invalidation_hooks)
    for hook in hooks:
        hook()


def _default_collection() -> Collection:
    """Return the collection created by ``chroma_client.py`` (single shared client)."""
    try:
        from chroma_client import collection
    except ModuleNotFoundError:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from chroma_client import collection
    return collection


def _resolve_collection(collection: Collection | None) -> Collection:
    return collection if collection is not None else _default_collection()


def get_vector_store(collection: Collection | None = None) -> ChromaVectorStore:
    """Wrap the existing ChromaDB collection in a cached LlamaIndex ``ChromaVectorStore``."""
    col = _resolve_collection(collection)
    store = _vector_store_cache.get(col)
    if store is not None:
        return store
    return _vector_store_cache.set(col, ChromaVectorStore(chroma_collection=col))


def get_index(
    collection: Collection | None = None, embed_model: BaseEmbedding | None = None
) -> VectorStoreIndex:
    """Build or reuse a cached LlamaIndex ``VectorStoreIndex`` backed by Chroma."""
    col = _resolve_collection(collection)
    active_embed = embed_model or get_embed_model()
    per_col = _index_cache.get(col)
    if per_col is None:
        per_col = _index_cache.set(col, {})
    cached = per_col.get(id(active_embed))
    if cached is not None and cached[0] is active_embed:
        return cached[1]
    vector_store = get_vector_store(col)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        embed_model=active_embed,
    )
    per_col[id(active_embed)] = (active_embed, index)
    return index


def get_retriever(
    top_k: int = 5,
    *,
    where: dict[str, Any] | None = None,
    mmr: bool = False,
    mmr_threshold: float = 0.5,
    collection: Collection | None = None,
    embed_model: BaseEmbedding | None = None,
) -> VectorIndexRetriever:
    """Return a LlamaIndex ``VectorIndexRetriever`` ready for query engines or routers."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    active_embed = embed_model or get_embed_model()
    index = get_index(collection=collection, embed_model=active_embed)
    kwargs: dict[str, Any] = {}
    if where:
        kwargs["where"] = where
    if mmr:
        kwargs["mmr_threshold"] = mmr_threshold
    return VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        vector_store_query_mode=(
            VectorStoreQueryMode.MMR if mmr else VectorStoreQueryMode.DEFAULT
        ),
        vector_store_kwargs=kwargs,
        embed_model=active_embed,
    )


# --------------------------------------------------------------------------- #
# Small-to-Big Section Cache & Distance / Metadata Helpers
# --------------------------------------------------------------------------- #
def _build_section_map(
    documents: Sequence[str], metadatas: Sequence[dict[str, Any] | None]
) -> dict[tuple[str, Any], list[SectionEntry]]:
    grouped: dict[tuple[str, Any], list[SectionEntry]] = defaultdict(list)
    for doc, meta in zip(documents, metadatas):
        if (
            doc
            and meta
            and meta.get("source_path") is not None
            and meta.get("section_id") is not None
        ):
            grouped[(str(meta["source_path"]), meta["section_id"])].append(
                (int(meta.get("part", 0)), doc, meta)
            )
    for entries in grouped.values():
        entries.sort(key=lambda entry: entry[0])
    return dict(grouped)


def _set_section_map(
    collection: Collection,
    total_count: int,
    documents: Sequence[str],
    metadatas: Sequence[dict[str, Any] | None],
) -> None:
    _section_cache.set(collection, (total_count, _build_section_map(documents, metadatas)))


def _get_section_map(
    collection: Collection, total_count: int
) -> dict[tuple[str, Any], list[SectionEntry]]:
    cached = _section_cache.get(collection)
    if cached is not None and cached[0] == total_count:
        return cached[1]
    corpus = collection.get(include=["documents", "metadatas"])
    sec_map = _build_section_map(
        corpus.get("documents") or [], corpus.get("metadatas") or []
    )
    _section_cache.set(collection, (total_count, sec_map))
    return sec_map


def _expand_section(
    section_map: dict[tuple[str, Any], list[SectionEntry]], meta: dict[str, Any]
) -> tuple[str, int | None, int | None] | None:
    """Small-to-big merge for a matched chunk using the cached section map."""
    sp, sid = meta.get("source_path"), meta.get("section_id")
    if sp is None or sid is None:
        return None
    parts = section_map.get((str(sp), sid))
    if not parts:
        return None

    heading, hit_part = str(meta.get("article") or ""), int(meta.get("part", 0))

    def _join_parts(sel: list[SectionEntry]) -> str:
        out: list[str] = [sel[0][1]]
        seen_lines = {ln.strip() for ln in sel[0][1].splitlines() if ln.strip()}
        for _, doc, _ in sel[1:]:
            body = strip_heading(doc, heading)
            lines = body.splitlines()
            if len(lines) > 1 and lines[0].strip() in seen_lines:
                body = "\n".join(lines[1:])
            out.append(body)
            seen_lines.update(ln.strip() for ln in body.splitlines() if ln.strip())
        return "\n".join(out)

    selected = parts
    text = _join_parts(selected)
    if len(text) > MAX_SECTION_CHARS:
        hit_idx = next((i for i, (p, _, _) in enumerate(parts) if p == hit_part), 0)
        selected = parts[max(hit_idx - 1, 0) : hit_idx + 2]
        text = _join_parts(selected)

    starts = [int(m["page"]) for _, _, m in selected if m.get("page") not in (None, "")]
    ends = [
        int(m.get("page_end", m.get("page")))
        for _, _, m in selected
        if m.get("page_end", m.get("page")) not in (None, "")
    ]
    page = min(starts) if starts else None
    return text, page, (max(ends) if ends else page)


def _merge_where(
    where: dict[str, Any] | None,
    audience: str | None,
    *,
    allow_private: bool = False,
) -> dict[str, Any] | None:
    """Combine user ``where``, optional ``audience``, and fail-closed admin-only privacy guard."""
    clauses: list[dict[str, Any]] = []
    if where:
        clauses.append(where)
    if not allow_private:
        clauses.append({"audience": {"$ne": ADMIN_AUDIENCE}})
    if audience:
        if audience in {"khach_hang", "chu_san"}:
            clauses.append({"audience": {"$in": [audience, DEFAULT_AUDIENCE]}})
        else:
            clauses.append({"audience": audience})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _distance_space(collection: Collection) -> str:
    try:
        cfg = collection.configuration or {}
        space = (cfg.get("hnsw") or {}).get("space") or (cfg.get("spann") or {}).get("space")
        if space:
            return str(space)
    except Exception:
        pass
    return str((collection.metadata or {}).get("hnsw:space", "l2"))


def _distance_from_vecs(a: Sequence[float], b: Sequence[float], space: str) -> float:
    if space == "l2":
        return float(sum((x - y) ** 2 for x, y in zip(a, b)))
    return float(1.0 - sum(x * y for x, y in zip(a, b)))


def _distance_from_llama_score(similarity: float | None) -> float:
    if similarity is None or similarity <= 0:
        return 0.0
    dist = -math.log(min(similarity, 1.0))
    return 0.0 if abs(dist) < 1e-12 else float(dist)


def _cosine_score(distance: float, space: str) -> float:
    return float(1.0 - distance / 2.0) if space == "l2" else float(1.0 - distance)


def _page_label(page: int | None, page_end: int | None) -> str | None:
    if page is None:
        return None
    return str(page) if (page_end is None or page_end == page) else f"{page}-{page_end}"
