"""Document loaders (PDF, TXT, Markdown) and LlamaIndex ``TextNode`` builder."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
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
    ADMIN_AUDIENCE,
    AUDIENCE_RULES,
    CHUNK_MAX_CHARS,
    DEFAULT_AUDIENCE,
    MODEL_ID,
    MODEL_MAX_TOKENS,
    OCR_BACKEND,
    OCR_CACHE_DIR,
    PASSAGE_PREFIX,
    PIPELINE_VERSION,
    PRIVATE_KNOWLEDGE_DIR_NAME,
    DocumentLoadError,
    SourceFile,
)

if TYPE_CHECKING:
    from .models.embedding import E5Embedder

logger = logging.getLogger(__name__)

_ocr_parser: Any | None = None
_ocr_lock = threading.Lock()
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def get_ocr_parser() -> Any:
    """Lazy thread-safe singleton for ``LiteParse(ocr_backend='ocria-nano', output_format='markdown')``.

    Never calls ``models.pull(...)`` during document loading.
    """
    global _ocr_parser
    if _ocr_parser is None:
        with _ocr_lock:
            if _ocr_parser is None:
                from liteparse import LiteParse

                _ocr_parser = LiteParse(
                    ocr_backend=OCR_BACKEND,
                    output_format="markdown",
                )
    return _ocr_parser


def _clean_ocr_markdown(text: str) -> str:
    """Light post-processing for Vietnamese OCR Markdown without altering numeric values."""
    normalized = _nfc(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.splitlines()]
    collapsed = _MULTI_BLANK_RE.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def _parse_with_ocr_cache(
    path: Path,
    *,
    file_hash: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[str, bool]:
    """Parse an image or scanned PDF via LiteParse with SHA-256 Markdown disk cache.

    Returns ``(markdown_text, from_cache)``.
    """
    target_path = Path(path).resolve()
    digest = file_hash or _file_sha256(target_path)
    target_cache_dir = Path(cache_dir) if cache_dir is not None else OCR_CACHE_DIR
    cache_file = target_cache_dir / f"{digest}.md"

    if cache_file.is_file():
        try:
            cached = cache_file.read_text(encoding="utf-8").strip()
            if cached:
                logger.info("OCR cache HIT for %s (%s)", target_path.name, cache_file.name)
                return cached, True
        except OSError as exc:
            logger.warning("Failed to read OCR cache %s: %s", cache_file, exc)

    try:
        parser = get_ocr_parser()
        result = parser.parse(target_path)
        raw_text = getattr(result, "text", None)
        if raw_text is None:
            raw_text = str(result or "")
    except Exception as exc:
        raise DocumentLoadError(f"OCR failed for {target_path.name}: {exc}") from exc

    cleaned = _clean_ocr_markdown(raw_text)
    if cleaned:
        try:
            target_cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = target_cache_dir / f".{digest}.md.tmp"
            tmp_file.write_text(cleaned, encoding="utf-8")
            tmp_file.replace(cache_file)
            logger.info("OCR cache SAVED for %s (%s)", target_path.name, cache_file.name)
        except OSError as exc:
            logger.warning("Failed to write OCR cache %s: %s", cache_file, exc)
    return cleaned, False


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


def is_private_source_path(source_path: str | None) -> bool:
    """Return True when ``source_path`` resides inside ``private_company_knowledge/``."""
    if not source_path:
        return False
    parts = [part.casefold() for part in Path(_nfc(source_path)).parts]
    return PRIVATE_KNOWLEDGE_DIR_NAME.casefold() in parts


def detect_audience(source: str, source_path: str | None = None) -> str:
    """Infer document audience label from relative path (private -> ``admin``) or file name."""
    if is_private_source_path(source_path):
        return ADMIN_AUDIENCE
    name = _nfc(source).upper()
    return next((label for kw, label in AUDIENCE_RULES if kw in name), DEFAULT_AUDIENCE)


def _read_pdf_pages(
    path: Path,
    *,
    file_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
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
        if pages:
            return pages
        # Fallback to LiteParse OCR for scanned PDFs that have no extractable text layer
        logger.info("%s has no extractable text layer; falling back to LiteParse OCR", path.name)
        ocr_text, _ = _parse_with_ocr_cache(path, file_hash=file_hash, cache_dir=cache_dir)
        return [{"text": ocr_text, "page": 1}] if ocr_text else []
    except ImportError:
        from llama_index.readers.file import PDFReader

        page_docs = PDFReader(return_full_document=False).load_data(file=path)
        pages = [
            {"text": text, "page": page_no}
            for page_no, doc in enumerate(page_docs, start=1)
            if (text := (doc.get_content(metadata_mode=MetadataMode.NONE) or "").strip())
        ]
        if pages:
            return pages
        ocr_text, _ = _parse_with_ocr_cache(path, file_hash=file_hash, cache_dir=cache_dir)
        return [{"text": ocr_text, "page": 1}] if ocr_text else []
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Cannot open PDF {path.name}: {exc}") from exc


def _read_image_pages(
    path: Path,
    *,
    file_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    ocr_text, _ = _parse_with_ocr_cache(path, file_hash=file_hash, cache_dir=cache_dir)
    return [{"text": ocr_text, "page": 1}] if ocr_text else []


def _read_text_pages(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("%s is not valid UTF-8, undecodable bytes replaced", path.name)
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DocumentLoadError(f"Cannot read {path.name}: {exc}") from exc
    return [{"text": text, "page": None}] if (text := raw.strip()) else []


def load_pages(
    info: SourceFile,
    *,
    file_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract raw page dicts from a PDF, image (OCR), TXT, or Markdown source file."""
    if info.file_type == "image":
        return _read_image_pages(info.path, file_hash=file_hash, cache_dir=cache_dir)
    if info.file_type == "pdf":
        return _read_pdf_pages(info.path, file_hash=file_hash, cache_dir=cache_dir)
    return _read_text_pages(info.path)


def build_nodes(
    info: SourceFile, file_hash: str, embedder: E5Embedder
) -> list[TextNode]:
    """Read file and build LlamaIndex ``TextNode``s using ``functions.chunker``."""
    pages = load_pages(info, file_hash=file_hash)
    if not pages:
        return []
    chunks: list[ChunkerChunk] = chunk_pages(pages, max_chars=CHUNK_MAX_CHARS)
    if not chunks:
        return []

    doc_key = _doc_key(info.source_path)
    doc_title = _nfc(Path(info.source).stem)
    is_private = is_private_source_path(info.source_path)
    audience = detect_audience(info.source, info.source_path)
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
            "is_private": is_private,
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
