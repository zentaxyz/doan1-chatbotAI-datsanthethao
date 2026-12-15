"""Vector store access (ChromaDB + LlamaIndex) and incremental sync."""

from .chroma import (
    _cosine_score,
    _default_collection,
    _distance_from_llama_score,
    _distance_from_vecs,
    _distance_space,
    _expand_section,
    _get_section_map,
    _merge_where,
    _page_label,
    _resolve_collection,
    _section_cache,
    _set_section_map,
    _WeakCollectionCache,
    get_index,
    get_retriever,
    get_vector_store,
    invalidate_vector_caches,
    register_cache_invalidator,
)
from .sync import (
    _delete_source_nodes,
    _needs_reindex,
    _upsert_nodes,
    load_manifest,
    scan_knowledge_dir,
    sync_knowledge,
)

__all__ = [
    "get_index",
    "get_retriever",
    "get_vector_store",
    "invalidate_vector_caches",
    "load_manifest",
    "register_cache_invalidator",
    "scan_knowledge_dir",
    "sync_knowledge",
]
