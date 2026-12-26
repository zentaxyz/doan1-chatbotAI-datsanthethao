"""Hybrid search (Dense + bm25s + RRF), ONNX Jina reranking, and prompt formatting."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import bm25s
from llama_index.core.schema import MetadataMode
from llama_index.core.vector_stores.types import VectorStoreQuery

from utils.telemetry import get_current_tracer

from .config import (
    ADMIN_AUDIENCE,
    AUDIENCE_FALLBACK_SCORE,
    DEFAULT_AUDIENCE,
    DEFAULT_MIN_SCORE,
    DEFAULT_RELATIVE_MARGIN,
    DEFAULT_RERANK_MIN_SCORE,
    GUIDES_URL_PREFIX,
    MAX_CONTEXT_CHARS,
    MAX_RESPONSE_IMAGES,
    RERANK_CANDIDATE_CAP,
    RetrievedChunk,
)
from .loaders import _nfc, is_private_source_path
from .models import (
    E5Embedder,
    JinaReranker,
    get_embed_model,
    get_embedder,
    get_reranker,
)
from .vector.chroma import (
    _cosine_score,
    _distance_from_llama_score,
    _distance_from_vecs,
    _distance_space,
    _expand_section,
    _get_section_map,
    _merge_where,
    _page_label,
    _resolve_collection,
    _set_section_map,
    _WeakCollectionCache,
    get_retriever,
    get_vector_store,
    invalidate_vector_caches,
    register_cache_invalidator,
)

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# BM25 (bm25s) & In-Memory Cache
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"\w+", re.UNICODE)
_VI_STOPWORDS = frozenset(
    {
        "là", "gì", "nào", "như", "thế", "bao", "lâu", "nhiêu", "tôi", "bạn",
        "có", "thể", "được", "không", "hay", "hoặc", "và", "với", "của", "cho",
        "các", "những", "một", "trong", "khi", "nếu", "thì", "mà", "về", "từ",
        "đến", "trên", "theo", "đối", "vào", "ra", "này", "đó", "đã", "sẽ",
        "vẫn", "phải", "cần", "bị", "do", "ở", "tại", "so", "thay", "vì",
    }
)


def _tokenize_words(text: str) -> list[str]:
    return _WORD.findall(_nfc(text).lower())


def _bm25_features(text: str) -> list[str]:
    words = _tokenize_words(text)
    unigrams = [
        w for w in words if w not in _VI_STOPWORDS and (len(w) > 1 or w.isdigit())
    ]
    bigrams = [
        f"{a}_{b}"
        for a, b in zip(words, words[1:])
        if a not in _VI_STOPWORDS or b not in _VI_STOPWORDS
    ]
    return unigrams + bigrams


def _heading_prefixed_text(document: str, meta: dict[str, Any] | None) -> str:
    meta = meta or {}
    chapter = str(meta.get("chapter") or "").strip()
    article = str(meta.get("article") or "").strip()
    parts: list[str] = []
    if chapter and not document.startswith(chapter):
        parts.append(chapter)
    if article and not document.startswith(article):
        parts.append(article)
    return f"{' > '.join(parts)}\n{document}" if parts else document


@dataclass(frozen=True)
class _BM25Corpus:
    ids: tuple[str, ...]
    retriever: bm25s.BM25 | None


_bm25_cache: _WeakCollectionCache[dict[tuple[int, str], _BM25Corpus]] = (
    _WeakCollectionCache()
)
register_cache_invalidator(_bm25_cache.clear)


def invalidate_bm25_cache() -> None:
    """Clear in-memory BM25 and section expansion caches."""
    invalidate_vector_caches()


def _where_cache_key(where: dict[str, Any] | None) -> str:
    return json.dumps(where, sort_keys=True, ensure_ascii=False, default=str) if where else ""


def _get_bm25_corpus(
    collection: Collection, where: dict[str, Any] | None, total_count: int
) -> _BM25Corpus:
    per_col = _bm25_cache.get(collection)
    if per_col is None:
        per_col = _bm25_cache.set(collection, {})
    key = (total_count, _where_cache_key(where))
    if key in per_col:
        return per_col[key]

    corpus = collection.get(where=where, include=["documents", "metadatas"])
    ids = tuple(corpus.get("ids") or [])
    documents, metadatas = corpus.get("documents") or [], corpus.get("metadatas") or []
    if where is None:
        _set_section_map(collection, total_count, documents, metadatas)

    if not ids:
        built = _BM25Corpus(ids=(), retriever=None)
    else:
        tokens = [
            _bm25_features(_heading_prefixed_text(d, m))
            for d, m in zip(documents, metadatas)
        ]
        retriever = bm25s.BM25(k1=1.5, b=0.4)
        retriever.index(tokens, show_progress=False)
        built = _BM25Corpus(ids=ids, retriever=retriever)
    per_col[key] = built
    return built


def _bm25_rank(query: str, corpus: _BM25Corpus, limit: int) -> list[str]:
    if not corpus.ids or corpus.retriever is None:
        return []
    q_tokens = _bm25_features(query)
    if not q_tokens:
        return []
    indices, scores = corpus.retriever.retrieve(
        [q_tokens], k=min(limit, len(corpus.ids)), show_progress=False
    )
    return [
        corpus.ids[int(idx)]
        for idx, sc in zip(indices[0], scores[0])
        if float(sc) > 0.0
    ]


# --------------------------------------------------------------------------- #
# Hybrid Retrieval, Reranking & Formatting
# --------------------------------------------------------------------------- #
def _has_exact_identifier_match(query: str, document: str) -> bool:
    q_codes = {
        t for t in _tokenize_words(query) if any(c.isdigit() for c in t) and len(t) >= 3
    }
    return bool(q_codes and (q_codes & set(_tokenize_words(document))))


def _rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def _to_result(
    chunk_id: str,
    document: str,
    meta: dict[str, Any] | None,
    distance: float,
    score: float,
    *,
    page_override: int | None = None,
    page_end_override: int | None = None,
) -> RetrievedChunk:
    meta = meta or {}
    raw_page = meta.get("page")
    raw_end = meta.get("page_end", raw_page)
    page = (
        page_override
        if page_override is not None
        else (int(raw_page) if raw_page not in (None, "") else None)
    )
    page_end = (
        page_end_override
        if page_end_override is not None
        else (int(raw_end) if raw_end not in (None, "") else page)
    )
    raw_sec = meta.get("section")
    return RetrievedChunk(
        content=document,
        source=str(meta.get("source", "")),
        page=page,
        page_end=page_end,
        page_label=_page_label(page, page_end),
        chunk_id=chunk_id,
        distance=float(distance),
        score=float(score),
        section=str(raw_sec) if raw_sec not in (None, "") else None,
        article=str(meta.get("article", "")),
        chapter=str(meta.get("chapter", "")),
        audience=str(meta.get("audience", DEFAULT_AUDIENCE)),
        source_path=str(meta.get("source_path", "")),
        chunk_index=int(meta.get("chunk_index", -1)),
        image_url=str(meta.get("image_url") or ""),
        image_title=str(meta.get("image_title") or ""),
    )


def _fetch_candidates(
    col: Collection,
    cleaned_query: str,
    *,
    top_k: int,
    total: int,
    space: str,
    effective_where: dict[str, Any] | None,
    hybrid: bool,
    expand: bool,
    use_reranker: bool,
    active_embedder: E5Embedder,
) -> list[tuple[str, str, dict[str, Any], float]]:
    if not hybrid:
        fetch_k = min(
            max(top_k * 3, RERANK_CANDIDATE_CAP) if (expand or use_reranker) else top_k,
            total,
        )
        llama_embed = getattr(active_embedder, "embed_model", None) or get_embed_model()
        retriever = get_retriever(
            top_k=fetch_k, where=effective_where, collection=col, embed_model=llama_embed
        )
        return [
            (
                item.node.node_id,
                item.node.get_content(metadata_mode=MetadataMode.NONE),
                item.node.metadata or {},
                _distance_from_llama_score(item.score),
            )
            for item in retriever.retrieve(cleaned_query)
        ]

    candidates = min(max(top_k * 4, 20), total)
    query_vec = active_embedder.embed_query(cleaned_query)
    vs_kwargs: dict[str, Any] = {"where": effective_where} if effective_where else {}
    vs_result = get_vector_store(col).query(
        VectorStoreQuery(query_embedding=query_vec, similarity_top_k=candidates),
        **vs_kwargs,
    )

    vec_ids: list[str] = []
    dense_map: dict[str, tuple[str, dict[str, Any], float]] = {}
    for node, sim in zip(vs_result.nodes or [], vs_result.similarities or []):
        vec_ids.append(node.node_id)
        dense_map[node.node_id] = (
            node.get_content(metadata_mode=MetadataMode.NONE),
            node.metadata or {},
            _distance_from_llama_score(sim),
        )

    keyword_ids = _bm25_rank(
        cleaned_query, _get_bm25_corpus(col, effective_where, total), candidates
    )
    fused = _rrf([vec_ids, keyword_ids])
    if not fused:
        return []

    cap = (
        min(max(top_k * 3, 12), RERANK_CANDIDATE_CAP)
        if use_reranker
        else max(top_k * 3, 15)
    )
    candidate_ids = [doc_id for doc_id, _ in fused[:cap]]
    missing_ids = [doc_id for doc_id in candidate_ids if doc_id not in dense_map]
    if missing_ids:
        got = col.get(ids=missing_ids, include=["documents", "metadatas", "embeddings"])
        for cid, doc, meta, emb in zip(
            got["ids"], got["documents"], got["metadatas"], got["embeddings"]
        ):
            dense_map[cid] = (
                doc,
                meta or {},
                _distance_from_vecs(query_vec, list(emb), space),
            )
    return [(doc_id, *dense_map[doc_id]) for doc_id in candidate_ids if doc_id in dense_map]


_GUIDE_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reset", re.compile(r"quên mật khẩu|khôi phục mật khẩu|mất mật khẩu|đặt lại mật khẩu|lấy lại mật khẩu", re.IGNORECASE)),
    ("register", re.compile(r"đăng ký|tạo tài khoản|mở tài khoản", re.IGNORECASE)),
    ("login", re.compile(r"đăng nhập", re.IGNORECASE)),
    ("web", re.compile(r"chức năng.*(?:web|website|giao diện|alobooking|sportai)|tính năng.*(?:web|website|giao diện|alobooking|sportai)|(?:web|website|giao diện|alobooking|sportai).*(?:chức năng|tính năng)|cuộc trò chuyện mới|cách dùng.*web|sử dụng.*web|sài.*web|xài.*web", re.IGNORECASE)),
)
_GUIDE_OWNER_RE = re.compile(r"chủ sân|\bmst\b|mã số thuế|quản lý sân", re.IGNORECASE)
_GUIDE_CUSTOMER_RE = re.compile(r"khách hàng|khách đặt sân|tài khoản khách", re.IGNORECASE)


def _guide_intent_adjustment(query: str, meta: dict[str, Any]) -> float:
    """Small score tie-breaker for visual guide chunks (compensates light OCR accent noise)."""
    if not meta.get("image_url"):
        return 0.0
    title = str(meta.get("image_title") or meta.get("article") or "").lower()
    if not title:
        return 0.0
    q_actions = {name for name, pat in _GUIDE_ACTION_PATTERNS if pat.search(query)}
    if "reset" in q_actions:
        q_actions.discard("login")
    t_actions = {name for name, pat in _GUIDE_ACTION_PATTERNS if pat.search(title)}
    adj = 0.0
    if q_actions and t_actions:
        if q_actions & t_actions:
            adj += 0.25 if "web" in (q_actions & t_actions) else 0.16
        else:
            adj -= 0.12
    q_owner = bool(_GUIDE_OWNER_RE.search(query))
    q_cust = bool(_GUIDE_CUSTOMER_RE.search(query))
    t_owner = bool(_GUIDE_OWNER_RE.search(title))
    t_cust = bool(_GUIDE_CUSTOMER_RE.search(title))
    if q_owner and not q_cust:
        if t_owner and not t_cust:
            adj += 0.08
        elif t_cust and not t_owner:
            adj -= 0.08
    elif q_cust and not q_owner:
        if t_cust and not t_owner:
            adj += 0.08
        elif t_owner and not t_cust:
            adj -= 0.08
    return adj


def _select_and_expand(
    col: Collection,
    total: int,
    raw_hits: Sequence[tuple[str, str, dict[str, Any], float]],
    *,
    query: str,
    top_k: int,
    space: str,
    hybrid: bool,
    min_score: float | None,
    relative_margin: float | None,
    expand: bool,
    use_reranker: bool,
    rerank_min_score: float | None,
    active_reranker: JinaReranker | None,
    raw_top1_holder: list[float] | None = None,
) -> list[RetrievedChunk]:
    if not raw_hits:
        return []

    scored: list[tuple[str, str, dict[str, Any], float, float]] = []
    if use_reranker and active_reranker is not None:
        pool = list(raw_hits[:RERANK_CANDIDATE_CAP])
        rr_scores = active_reranker.score_pairs(
            query, [_heading_prefixed_text(doc, meta) for _, doc, meta, _ in pool]
        )
        if rr_scores and raw_top1_holder is not None:
            raw_top1_holder.append(float(max(rr_scores)))
        adjusted_pool = [
            (cid, doc, meta, dist, float(rr_score) + _guide_intent_adjustment(query, meta), float(rr_score))
            for (cid, doc, meta, dist), rr_score in zip(pool, rr_scores)
        ]
        for cid, doc, meta, dist, adj_score, raw_rr in sorted(
            adjusted_pool, key=lambda x: x[4], reverse=True
        ):
            exact_id = _has_exact_identifier_match(query, doc)
            is_guide = bool(meta.get("image_url"))
            effective_min = (
                max(0.20, rerank_min_score - 0.18)
                if (rerank_min_score is not None and is_guide)
                else rerank_min_score
            )
            check_score = adj_score if is_guide else raw_rr
            if effective_min is not None and check_score < effective_min and not exact_id:
                continue
            scored.append((cid, doc, meta, dist, min(1.0, max(0.0, check_score))))
    else:
        top_cosine: float | None = None
        for cid, doc, meta, dist in raw_hits:
            cos = _cosine_score(dist, space)
            exact_id = _has_exact_identifier_match(query, doc)
            if min_score is not None and cos < min_score and not exact_id:
                continue
            if not hybrid:
                if top_cosine is None:
                    top_cosine = cos
                elif (
                    relative_margin is not None
                    and cos < top_cosine - relative_margin
                    and not exact_id
                ):
                    continue
            scored.append((cid, doc, meta, dist, cos))

    winners: list[tuple[str, str, dict[str, Any], float, float]] = []
    seen_sections: set[tuple[str, Any]] = set()
    for entry in scored:
        cid, _doc, meta, _dist, _sc = entry
        sp = str(meta.get("source_path") or meta.get("source") or "")
        sid = meta.get("section_id")
        dedup_key = (sp, sid) if (expand and sid is not None) else ("node", cid)
        if dedup_key in seen_sections:
            continue
        seen_sections.add(dedup_key)
        winners.append(entry)
        if len(winners) >= top_k:
            break

    if not winners:
        return []

    section_map = _get_section_map(col, total) if expand else {}
    results: list[RetrievedChunk] = []
    total_chars = 0
    for cid, doc, meta, dist, score in winners:
        text, p_ovr, pe_ovr = doc, None, None
        if expand and (expanded := _expand_section(section_map, meta)) is not None:
            text, p_ovr, pe_ovr = expanded
        if results and total_chars + len(text) > MAX_CONTEXT_CHARS:
            text, p_ovr, pe_ovr = doc, None, None
            if total_chars + len(text) > MAX_CONTEXT_CHARS:
                break
        total_chars += len(text)
        results.append(
            _to_result(
                cid,
                text,
                meta,
                dist,
                score,
                page_override=p_ovr,
                page_end_override=pe_ovr,
            )
        )
    return results


def _is_private_meta(meta: dict[str, Any] | None) -> bool:
    if not meta:
        return False
    return (
        str(meta.get("audience") or "").strip().lower() == ADMIN_AUDIENCE
        or bool(meta.get("is_private"))
        or is_private_source_path(str(meta.get("source_path") or ""))
    )


def search_knowledge(
    query: str,
    top_k: int = 5,
    *,
    where: dict[str, Any] | None = None,
    audience: str | None = None,
    allow_private: bool = False,
    hybrid: bool = False,
    expand: bool = True,
    min_score: float | None = DEFAULT_MIN_SCORE,
    relative_margin: float | None = DEFAULT_RELATIVE_MARGIN,
    use_reranker: bool = True,
    rerank_min_score: float | None = DEFAULT_RERANK_MIN_SCORE,
    collection: Collection | None = None,
    embedder: E5Embedder | None = None,
    reranker: JinaReranker | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the ``top_k`` most relevant chunks/articles (LlamaIndex + bm25s + ONNX Jina Reranker).

    Private documents inside ``private_company_knowledge/`` (``audience='admin'``)
    are strictly hidden unless ``allow_private=True`` is explicitly passed by the backend.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not allow_private and audience == ADMIN_AUDIENCE:
        return []

    col = _resolve_collection(collection)
    total = col.count()
    if total == 0:
        logger.warning("Knowledge collection is empty; run sync_knowledge() first")
        return []

    space = _distance_space(col)
    active_embedder = embedder or get_embedder()
    active_reranker = (reranker or get_reranker()) if use_reranker else None
    cleaned_query = query.strip()

    raw_top1_scores: list[float] = []

    def _run_once(aud: str | None) -> list[RetrievedChunk]:
        raw_hits = _fetch_candidates(
            col,
            cleaned_query,
            top_k=top_k,
            total=total,
            space=space,
            effective_where=_merge_where(where, aud, allow_private=allow_private),
            hybrid=hybrid,
            expand=expand,
            use_reranker=use_reranker,
            active_embedder=active_embedder,
        )
        if not allow_private:
            raw_hits = [hit for hit in raw_hits if not _is_private_meta(hit[2])]
        return _select_and_expand(
            col,
            total,
            raw_hits,
            query=cleaned_query,
            top_k=top_k,
            space=space,
            hybrid=hybrid,
            min_score=min_score,
            relative_margin=relative_margin,
            expand=expand,
            use_reranker=use_reranker,
            rerank_min_score=rerank_min_score,
            active_reranker=active_reranker,
            raw_top1_holder=raw_top1_scores,
        )

    results = _run_once(audience)
    if audience is not None and (
        not results or (use_reranker and results[0]["score"] < AUDIENCE_FALLBACK_SCORE)
    ):
        logger.info(
            "Low-confidence/empty hits with audience=%s (top=%.4f); retrying unfiltered",
            audience,
            results[0]["score"] if results else 0.0,
        )
        unfiltered = _run_once(None)
        if not results or (
            unfiltered and unfiltered[0]["score"] > results[0]["score"] + 0.08
        ):
            results = unfiltered
    tracer = get_current_tracer()
    if tracer is not None:
        observed_top1 = (
            results[0]["score"]
            if results
            else (max(raw_top1_scores) if raw_top1_scores else None)
        )
        tracer.record_rag_score(observed_top1)
    return results


# --------------------------------------------------------------------------- #
# Context & Source Formatting
# --------------------------------------------------------------------------- #
_ARTICLE_PREFIX_RE = re.compile(r"(?im)^điều\s+\d+[a-z]?\s*[.:–—-]?\s*")


def _merge_page_ranges(pages: set[int]) -> str:
    if not pages:
        return ""
    sorted_pages = sorted(pages)
    ranges: list[str] = []
    start = end = sorted_pages[0]
    for p in sorted_pages[1:]:
        if p <= end + 1:
            end = p
        else:
            ranges.append(f"{start}-{end}" if start != end else str(start))
            start = end = p
    ranges.append(f"{start}-{end}" if start != end else str(start))
    return ", ".join(ranges)


def format_images(
    results: Sequence[RetrievedChunk],
    *,
    max_images: int = MAX_RESPONSE_IMAGES,
) -> list[tuple[str, str]]:
    """Return deduplicated ``(title, image_url)`` pairs for safe public guide images."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for r in results:
        url = str(r.get("image_url") or "").strip()
        if not url or not url.startswith(f"{GUIDES_URL_PREFIX}/") or url in seen:
            continue
        title = str(r.get("image_title") or r.get("article") or "Ảnh hướng dẫn").strip()
        seen.add(url)
        out.append((title, url))
        if len(out) >= max_images:
            break
    return out


def format_sources(results: Sequence[RetrievedChunk]) -> str:
    """Gộp nguồn theo từng file và gộp các số trang trùng hoặc liền kề."""
    grouped: dict[str, set[int]] = {}
    for r in results:
        source = r.get("source", "").strip()
        if not source:
            continue
        pages = grouped.setdefault(source, set())
        page = r.get("page")
        page_end = r.get("page_end")
        if page is not None:
            end = page_end if (page_end is not None and page_end >= page) else page
            pages.update(range(int(page), int(end) + 1))
    return "\n".join(
        f"- {src} (trang {_merge_page_ranges(pgs)})" if pgs else f"- {src}"
        for src, pgs in grouped.items()
    )


def format_context(
    results: Sequence[RetrievedChunk],
    *,
    include_sources: bool = False,
    strip_article_numbers: bool = True,
) -> str:
    """Định dạng context gửi cho LLM (mặc định ẩn tên file và bỏ tiền tố 'Điều N.')."""
    blocks = []
    for i, r in enumerate(results, start=1):
        content = (
            _ARTICLE_PREFIX_RE.sub("", r["content"]).strip()
            if strip_article_numbers
            else r["content"]
        )
        if include_sources:
            label = r.get("page_label") or (
                str(r["page"]) if r.get("page") is not None else None
            )
            where = f"{r['source']}, trang {label}" if label else r["source"]
            blocks.append(f"[{i}] ({where})\n{content}")
        else:
            blocks.append(f"[{i}]\n{content}")
    return "\n\n".join(blocks)
