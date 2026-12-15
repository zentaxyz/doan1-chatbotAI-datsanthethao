"""Incremental change-detection manifest and safe ChromaDB synchronization."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.core.vector_stores.utils import node_to_metadata_dict
from llama_index.vector_stores.chroma import ChromaVectorStore

from ..config import (
    DELETE_BATCH_SIZE,
    KNOWLEDGE_DIR,
    MANIFEST_PAGE_SIZE,
    MODEL_ID,
    PIPELINE_VERSION,
    SUPPORTED_EXTENSIONS,
    UPSERT_BATCH_SIZE,
    IndexedFile,
    KnowledgeError,
    SourceFile,
    SyncReport,
)
from ..loaders import _file_sha256, _nfc, build_nodes
from ..models.embedding import E5Embedder, get_embedder
from .chroma import _resolve_collection, get_vector_store, invalidate_vector_caches

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

logger = logging.getLogger(__name__)


def scan_knowledge_dir(knowledge_dir: Path) -> dict[str, SourceFile]:
    """Scan ``knowledge_dir`` recursively for supported document files."""
    files: dict[str, SourceFile] = {}
    for path in sorted(knowledge_dir.rglob("*")):
        file_type = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
        if file_type is None or not path.is_file() or path.name.startswith(("~$", ".")):
            continue
        stat = path.stat()
        source_path = _nfc(path.relative_to(knowledge_dir).as_posix())
        files[source_path] = SourceFile(
            path=path,
            source=_nfc(path.name),
            source_path=source_path,
            file_type=file_type,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        )
    return files


def load_manifest(collection: Collection) -> dict[str, IndexedFile]:
    """Rebuild the per-file index state from node metadata stored in ChromaDB."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    offset = 0
    while True:
        batch = collection.get(
            include=["metadatas"], limit=MANIFEST_PAGE_SIZE, offset=offset
        )
        for meta in batch.get("metadatas") or []:
            if meta and meta.get("source_path"):
                grouped[str(meta["source_path"])].append(meta)
        if len(batch.get("ids") or []) < MANIFEST_PAGE_SIZE:
            break
        offset += MANIFEST_PAGE_SIZE

    return {
        sp: IndexedFile(
            file_hash=str(metas[0].get("file_hash", "")),
            size=int(metas[0].get("file_size", -1)),
            mtime_ns=int(metas[0].get("file_mtime_ns", "-1")),
            pipeline_version=str(metas[0].get("pipeline_version", "")),
            embedding_model=str(metas[0].get("embedding_model", "")),
            chunk_count=len(metas),
        )
        for sp, metas in grouped.items()
    }


def _needs_reindex(
    info: SourceFile, old: IndexedFile | None, force: bool
) -> tuple[bool, str, str]:
    if (
        old is not None
        and not force
        and old.pipeline_version == PIPELINE_VERSION
        and old.embedding_model == MODEL_ID
    ):
        if old.size == info.size and old.mtime_ns == info.mtime_ns:
            return False, old.file_hash, "size+mtime unchanged"
        file_hash = _file_sha256(info.path)
        if file_hash == old.file_hash:
            return False, file_hash, "content hash unchanged"
        return True, file_hash, "content changed"
    reason = "new file" if old is None else ("forced" if force else "pipeline/model changed")
    return True, _file_sha256(info.path), reason


def _embed_nodes_with_pipeline(
    nodes: Sequence[TextNode], embedder: E5Embedder
) -> list[TextNode]:
    """Attach 384-dim ``passage: `` embeddings via LlamaIndex ``IngestionPipeline``."""
    if not nodes:
        return []
    embed_component = getattr(embedder, "embed_model", None)
    if isinstance(embed_component, BaseEmbedding) and type(embedder) is E5Embedder:
        processed = IngestionPipeline(transformations=[embed_component]).run(
            nodes=list(nodes), show_progress=False
        )
        return [n for n in processed if isinstance(n, TextNode)]

    vectors = embedder.embed_passages(
        [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
    )
    for node, vec in zip(nodes, vectors):
        node.embedding = list(vec)
    return list(nodes)


def _upsert_nodes(
    vector_store: ChromaVectorStore,
    collection: Collection,
    nodes: Sequence[TextNode],
) -> None:
    """Safely upsert LlamaIndex ``TextNode``s into ChromaDB before deleting stale IDs."""
    for start in range(0, len(nodes), UPSERT_BATCH_SIZE):
        batch = nodes[start : start + UPSERT_BATCH_SIZE]
        metadatas = []
        for node in batch:
            meta = node_to_metadata_dict(
                node, remove_text=True, flat_metadata=vector_store.flat_metadata
            )
            metadatas.append({k: ("" if v is None else v) for k, v in meta.items()})
        collection.upsert(
            ids=[n.node_id for n in batch],
            embeddings=[n.get_embedding() for n in batch],
            metadatas=metadatas,
            documents=[n.get_content(metadata_mode=MetadataMode.NONE) for n in batch],
        )


def _ids_for_source(collection: Collection, source_path: str) -> set[str]:
    return set(collection.get(where={"source_path": source_path}, include=[])["ids"])


def _delete_source_nodes(
    vector_store: ChromaVectorStore, node_ids: Iterable[str]
) -> int:
    ids = sorted(node_ids)
    for start in range(0, len(ids), DELETE_BATCH_SIZE):
        vector_store.delete_nodes(node_ids=ids[start : start + DELETE_BATCH_SIZE])
    return len(ids)


def _invalidate_response_cache() -> None:
    """Clear Redis RAG response cache when knowledge files change (graceful on error)."""
    try:
        from cache import invalidate_rag_cache

        invalidate_rag_cache()
    except Exception as exc:
        logger.warning("Failed to invalidate RAG response cache after sync: %s", exc)


def sync_knowledge(
    knowledge_dir: str | Path | None = None,
    *,
    force: bool = False,
    collection: Collection | None = None,
    embedder: E5Embedder | None = None,
) -> SyncReport:
    """Incrementally synchronize ``knowledge_dir`` into ChromaDB via LlamaIndex.

    Upserts new nodes FIRST, then deletes only stale ``old_ids - new_ids``.
    """
    started = time.perf_counter()
    kdir = Path(knowledge_dir) if knowledge_dir is not None else KNOWLEDGE_DIR
    if not kdir.is_dir():
        raise KnowledgeError(f"Knowledge directory not found: {kdir}")

    col = _resolve_collection(collection)
    vector_store = get_vector_store(col)
    report = SyncReport()
    manifest = load_manifest(col)
    files = scan_knowledge_dir(kdir)
    logger.info("Sync %s: %d files on disk, %d indexed", kdir, len(files), len(manifest))

    for source_path in sorted(set(manifest) - set(files)):
        try:
            removed = _delete_source_nodes(vector_store, _ids_for_source(col, source_path))
            report.deleted.append(source_path)
            report.chunks_deleted += removed
        except Exception as exc:
            logger.exception("Failed to delete %s", source_path)
            report.failed[source_path] = f"delete failed: {exc}"

    for source_path, info in files.items():
        old = manifest.get(source_path)
        try:
            reindex, file_hash, reason = _needs_reindex(info, old, force)
            if not reindex:
                report.unchanged.append(source_path)
                continue

            logger.info("Indexing %s (%s)", source_path, reason)
            embedder = embedder or get_embedder()
            nodes = build_nodes(info, file_hash, embedder)
            old_ids = _ids_for_source(col, source_path) if old is not None else set()
            if not nodes:
                report.skipped[source_path] = "no extractable text"
                continue

            embedded_nodes = _embed_nodes_with_pipeline(nodes, embedder)
            new_ids = {n.node_id for n in embedded_nodes}
            _upsert_nodes(vector_store, col, embedded_nodes)
            stale_count = _delete_source_nodes(vector_store, old_ids - new_ids)

            report.chunks_deleted += stale_count
            report.chunks_upserted += len(embedded_nodes)
            (report.added if old is None else report.updated).append(source_path)
        except Exception as exc:
            logger.exception("Failed to index %s", source_path)
            report.failed[source_path] = str(exc)

    if report.changed:
        invalidate_vector_caches()
        if collection is None:
            _invalidate_response_cache()

    report.duration_s = time.perf_counter() - started
    logger.info("Sync finished: %s", report.summary())
    return report
