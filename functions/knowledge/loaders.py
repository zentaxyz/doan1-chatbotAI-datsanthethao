"""Document loaders (PDF, TXT, Markdown) and LlamaIndex ``TextNode`` builder."""

from __future__ import annotations

import hashlib
import logging
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llama_index.core.schema import (
    MetadataMode,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)

from functions.chunker import Chunk as ChunkerChunk
from functions.chunker import chunk_pages

from .config import (
    _EMBED_INCLUDED_KEYS,
    AUDIENCE_RULES,
    CHUNK_MAX_CHARS,
    DEFAULT_AUDIENCE,
    MODEL_ID,
    MODEL_MAX_TOKENS,
    PASSAGE_PREFIX,
    PIPELINE_VERSION,
    DocumentLoadError,
    SourceFile,
)

if TYPE_CHECKING:
    from .models.embedding import E5Embedder

logger = logging.getLogger(__name__)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _doc_key(source_path: str) -> str:
    return hashlib.sha1(source_path.encode("utf-8")).hexdigest()[:16]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def detect_audience(source: str) -> str:
    """Infer document audience label from file name."""
    name = _nfc(source).upper()
    return next((label for kw, label in AUDIENCE_RULES if kw in name), DEFAULT_AUDIENCE)


def _read_pdf_pages(path: Path) -> list[dict[str, Any]]:
    try:
        import fitz  # PyMuPDF

        pages: list[dict[str, Any]] = []
        with fitz.open(path) as pdf:
            for page_no, page in enumerate(pdf, start=1):
                text = (page.get_text("text") or "").strip()
                if text:
                    pages.append({"text": text, "page": page_no})
                else:
                    logger.warning("%s: page %d has no text layer", path.name, page_no)
        return pages
    except ImportError:
        from llama_index.readers.file import PDFReader

        page_docs = PDFReader(return_full_document=False).load_data(file=path)
        return [
            {"text": text, "page": page_no}
            for page_no, doc in enumerate(page_docs, start=1)
            if (text := (doc.get_content(metadata_mode=MetadataMode.NONE) or "").strip())
        ]
    except Exception as exc:
        raise DocumentLoadError(f"Cannot open PDF {path.name}: {exc}") from exc


def _read_text_pages(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("%s is not valid UTF-8, undecodable bytes replaced", path.name)
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DocumentLoadError(f"Cannot read {path.name}: {exc}") from exc
    return [{"text": text, "page": None}] if (text := raw.strip()) else []


def load_pages(info: SourceFile) -> list[dict[str, Any]]:
    """Extract raw page dicts from a PDF, TXT, or Markdown source file."""
    return (
        _read_pdf_pages(info.path)
        if info.file_type == "pdf"
        else _read_text_pages(info.path)
    )


def build_nodes(
    info: SourceFile, file_hash: str, embedder: E5Embedder
) -> list[TextNode]:
    """Read file and build LlamaIndex ``TextNode``s using ``functions.chunker``."""
    pages = load_pages(info)
    if not pages:
        return []
    chunks: list[ChunkerChunk] = chunk_pages(pages, max_chars=CHUNK_MAX_CHARS)
    if not chunks:
        return []

    doc_key = _doc_key(info.source_path)
    doc_title = _nfc(Path(info.source).stem)
    audience = detect_audience(info.source)
    indexed_at = datetime.now(UTC).isoformat(timespec="seconds")

    nodes: list[TextNode] = []
    for chunk in chunks:
        content = chunk.text.strip()
        if not content:
            continue
        section_label = " > ".join(p for p in (chunk.chapter, chunk.article) if p)
        metadata: dict[str, Any] = {
            "source": info.source,
            "source_path": info.source_path,
            "doc_title": doc_title,
            "audience": audience,
            "file_type": info.file_type,
            "file_hash": file_hash,
            "file_size": info.size,
            "file_mtime_ns": str(info.mtime_ns),
            "embedding_model": MODEL_ID,
            "pipeline_version": PIPELINE_VERSION,
            "indexed_at": indexed_at,
            "chunk_index": chunk.chunk,
            "char_count": len(content),
            "section_id": chunk.section,
            "part": chunk.part,
            "parts": chunk.parts,
            "article": chunk.article,
            "chapter": chunk.chapter,
        }
        if section_label:
            metadata["section"] = section_label
        if chunk.page is not None:
            metadata["page"] = chunk.page
        if chunk.page_end is not None:
            metadata["page_end"] = chunk.page_end

        page_num = chunk.page if chunk.page is not None else 0
        node = TextNode(
            id_=f"{doc_key}-p{page_num:04d}-c{chunk.chunk:04d}",
            text=content,
            metadata=metadata,
            excluded_embed_metadata_keys=[
                k for k in metadata if k not in _EMBED_INCLUDED_KEYS
            ],
            excluded_llm_metadata_keys=[
                k
                for k in metadata
                if k not in {"source", "page", "page_end", "section", "article", "chapter"}
            ],
            metadata_template="{key}: {value}",
            text_template="{metadata_str}\n{content}",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_key)},
        )
        embed_preview = PASSAGE_PREFIX + node.get_content(metadata_mode=MetadataMode.EMBED)
        if embedder.count_tokens(embed_preview) + 2 > MODEL_MAX_TOKENS:
            logger.warning(
                "%s chunk %d exceeds %d tokens", info.source, chunk.chunk, MODEL_MAX_TOKENS
            )
        nodes.append(node)
    return nodes
