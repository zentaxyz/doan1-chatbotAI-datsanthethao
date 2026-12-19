"""Comprehensive tests for functions/chunker.py and functions/knowledge.py.

Uses an in-memory ``chromadb.EphemeralClient`` collection per test so the real
``database/chroma`` store is never modified, and runs the real CPU ONNX
Multilingual-E5-small embedder + ONNX Jina Reranker v2.
"""

from __future__ import annotations

import gc
import os
import shutil
import time
import uuid
from pathlib import Path

import chromadb
import pytest
from pypdf import PdfReader

from functions import chunker as ck
from functions import knowledge as kn

PDF_NAME = "ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf"
PDF_SOURCE = kn.KNOWLEDGE_DIR / PDF_NAME

MD_TEXT = """# Chính sách vận hành sân

Điều 1. Hoàn tiền khi thời tiết xấu
Khi sân bị ngập nước do mưa lớn, khách hàng được hoàn lại 100% tiền đặt sân
hoặc được đổi sang khung giờ khác trong vòng 7 ngày. Mã chính sách: ZXQ-9917.

Điều 2. Giờ mở cửa
Sân mở cửa từ 5 giờ sáng đến 23 giờ đêm tất cả các ngày trong tuần.
"""


class CountingEmbedder:
    """Wraps the real ONNX E5Embedder and counts embedding calls."""

    def __init__(self, inner: kn.E5Embedder) -> None:
        self.inner = inner
        self.passage_calls = 0
        self.passages_embedded = 0
        self.query_calls = 0

    def count_tokens(self, text: str) -> int:
        return self.inner.count_tokens(text)

    def embed_passages(self, texts):
        self.passage_calls += 1
        self.passages_embedded += len(texts)
        return self.inner.embed_passages(texts)

    def embed_query(self, query: str):
        self.query_calls += 1
        return self.inner.embed_query(query)


@pytest.fixture(scope="session")
def embedder() -> kn.E5Embedder:
    return kn.get_embedder()


@pytest.fixture(scope="session")
def reranker() -> kn.JinaReranker:
    return kn.get_reranker()


@pytest.fixture(scope="session")
def chroma() -> chromadb.ClientAPI:
    return chromadb.EphemeralClient()


@pytest.fixture
def collection(chroma):
    name = f"test_{uuid.uuid4().hex[:12]}"
    col = chroma.get_or_create_collection(name=name)
    yield col
    chroma.delete_collection(name)


@pytest.fixture
def kdir(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge"
    directory.mkdir()
    shutil.copy2(PDF_SOURCE, directory / PDF_NAME)
    (directory / "chinh_sach.md").write_text(MD_TEXT, encoding="utf-8")
    (directory / "ignore.csv").write_text("unsupported", encoding="utf-8")
    return directory


@pytest.fixture
def indexed(kdir, collection, embedder):
    report = kn.sync_knowledge(kdir, collection=collection, embedder=embedder)
    return kdir, collection, report


# --------------------------------------------------------------------------- #
# 1. Chunker bug fixes (4 fixes)
# --------------------------------------------------------------------------- #
def test_chunker_keeps_clause_lead_in_when_splitting_long_subitems():
    pages = [
        {
            "page": 1,
            "text": (
                "Điều 20. Quy định về hoàn tiền\n"
                "1. Khách hàng được xem xét hoàn tiền trong các trường hợp sau đây:\n"
                "a) Đơn đặt sân bị hủy hợp lệ theo chính sách hoàn tiền đã công bố trước khi xác nhận đặt sân trực tuyến.\n"
                "b) Sân thể thao không thể cung cấp dịch vụ đúng khung giờ hoặc chất lượng như đã cam kết với khách hàng.\n"
                "c) Phát sinh sự cố trùng lịch do lỗi cập nhật lịch trống từ phía chủ sân hoặc lỗi kỹ thuật hệ thống.\n"
                "d) Xảy ra sự kiện bất khả kháng như mưa lớn, giông bão làm sân ngập nước không thể thi đấu an toàn.\n"
                "e) Các trường hợp đặc biệt khác được đơn vị vận hành và chủ sân thống nhất phê duyệt hoàn lại tiền."
            ),
        }
    ]
    chunks = ck.chunk_pages(pages, max_chars=360)
    assert len(chunks) >= 2
    lead_in = "1. Khách hàng được xem xét hoàn tiền trong các trường hợp sau đây:"
    assert all(lead_in in c.text for c in chunks), (
        "continuation chunks must preserve clause lead-in"
    )
    assert all(c.text.startswith("Điều 20. Quy định về hoàn tiền\n") for c in chunks)


def test_chunker_strips_bare_page_number_on_short_docs():
    pages = [
        {
            "page": 1,
            "text": "Điều 1. Quy định chung\nNội dung điều khoản trên trang đầu tiên.\n1",
        },
        {
            "page": 2,
            "text": "2\nĐiều 2. Thanh toán\nPhí dịch vụ là 50000 đồng.\n2",
        },
    ]
    cleaned = ck.strip_page_furniture(pages)
    assert cleaned[0]["text"].splitlines()[-1] != "1"
    assert cleaned[1]["text"].splitlines()[0] != "2"
    assert cleaned[1]["text"].splitlines()[-1] != "2"
    assert "50000" in cleaned[1]["text"]


def test_chunker_does_not_split_on_vietnamese_abbreviations():
    text = (
        "Thanh toán qua ngân hàng, ví điện tử, v.v. tùy theo phương thức đã chọn. "
        "Địa chỉ liên hệ tại Tp. Hà Nội do PGS. TS. Nguyễn Văn A và ThS. Trần B phụ trách theo STT. 1."
    )
    sentences = ck._split_sentences(text)
    assert len(sentences) == 2
    assert "v.v. tùy theo" in sentences[0]
    assert (
        "Tp. Hà Nội do PGS. TS. Nguyễn Văn A và ThS. Trần B phụ trách theo STT. 1."
        in sentences[1]
    )


def test_chunker_page_and_page_end_ignore_none_consistently():
    pages = [
        {"page": None, "text": "Điều 1. Quy định\n1. Khoản đầu không có số trang."},
        {"page": 2, "text": "2. Khoản thứ hai ở trang 2."},
        {"page": 3, "text": "3. Khoản thứ ba ở trang 3."},
    ]
    chunks = ck.chunk_pages(pages, max_chars=900)
    assert len(chunks) == 1
    assert chunks[0].page == 2
    assert chunks[0].page_end == 3


# --------------------------------------------------------------------------- #
# 2. ONNX E5 Embedding & LlamaIndex BaseEmbedding integration
# --------------------------------------------------------------------------- #
def test_onnx_embedding_384_dim_normalised_cpu_and_prefixes(embedder):
    assert embedder.dimension == 384
    assert embedder.device == "cpu"
    text = "Chính sách hoàn tiền khi hủy đơn"
    q = embedder.embed_query(text)
    p = embedder.embed_passages([text, "Giờ mở cửa sân"])
    assert len(q) == 384 and len(p) == 2 and all(len(v) == 384 for v in p)
    assert abs(sum(x * x for x in q) - 1.0) < 1e-4
    assert abs(sum(x * x for x in p[0]) - 1.0) < 1e-4
    # "query: " and "passage: " prefixes must produce distinct embeddings
    assert q != pytest.approx(p[0], abs=1e-3)


def test_singletons():
    assert kn.get_embedder() is kn.get_embedder()
    assert kn.get_reranker() is kn.get_reranker()


def test_llamaindex_base_embedding_index_and_retriever(indexed, embedder):
    from llama_index.core import VectorStoreIndex
    from llama_index.core.embeddings import BaseEmbedding
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core.schema import MetadataMode
    from llama_index.vector_stores.chroma import ChromaVectorStore

    _, col, _ = indexed
    embed_model = kn.get_embed_model()
    assert isinstance(embed_model, BaseEmbedding)
    assert embed_model is embedder.embed_model
    assert embed_model.query_instruction == "query: "
    assert embed_model.text_instruction == "passage: "

    vs = kn.get_vector_store(col)
    assert isinstance(vs, ChromaVectorStore)
    assert vs is kn.get_vector_store(col)

    index = kn.get_index(collection=col, embed_model=embed_model)
    assert isinstance(index, VectorStoreIndex)
    assert index is kn.get_index(collection=col, embed_model=embed_model)

    retriever = kn.get_retriever(top_k=3, collection=col, embed_model=embed_model)
    assert isinstance(retriever, VectorIndexRetriever)
    hits = retriever.retrieve("Hoàn tiền khi sân bị ngập nước do mưa")
    assert len(hits) == 3
    top_node = hits[0].node
    assert top_node.metadata["source"] == "chinh_sach.md"
    assert "ngập" in top_node.get_content(metadata_mode=MetadataMode.NONE)
    assert "file_hash" not in top_node.get_content(metadata_mode=MetadataMode.EMBED)
    assert "file_hash" not in top_node.get_content(metadata_mode=MetadataMode.LLM)


# --------------------------------------------------------------------------- #
# 3. Ingestion, Safe Sync & Metadata
# --------------------------------------------------------------------------- #
def test_ingestion_indexes_supported_files_only(indexed):
    _, col, report = indexed
    assert sorted(report.added) == sorted([PDF_NAME, "chinh_sach.md"])
    assert not report.failed and not report.updated and not report.deleted
    assert report.chunks_upserted == col.count() > 0
    sources = {m["source_path"] for m in col.get(include=["metadatas"])["metadatas"]}
    assert "ignore.csv" not in sources


def test_vectors_and_pdf_metadata(indexed):
    kdir, col, _ = indexed
    embs = col.get(limit=5, include=["embeddings"])["embeddings"]
    assert len(embs) == 5 and all(len(e) == 384 for e in embs)

    data = col.get(where={"source_path": PDF_NAME}, include=["metadatas"])
    num_pages = len(PdfReader(kdir / PDF_NAME).pages)
    assert len(set(data["ids"])) == len(data["ids"])
    for cid, meta in zip(data["ids"], data["metadatas"]):
        assert meta["source"] == PDF_NAME
        assert meta["file_type"] == "pdf"
        assert 1 <= meta["page"] <= num_pages
        assert f"-p{meta['page']:04d}-" in cid
        assert meta["embedding_model"] == kn.MODEL_ID
        assert meta["pipeline_version"] == kn.PIPELINE_VERSION


def test_resync_unchanged_and_touch_embeds_nothing(indexed, embedder):
    kdir, col, first = indexed
    spy = CountingEmbedder(embedder)
    report = kn.sync_knowledge(kdir, collection=col, embedder=spy)
    assert sorted(report.unchanged) == sorted(first.added)
    assert not report.changed and spy.passage_calls == 0

    md = kdir / "chinh_sach.md"
    future = time.time() + 120
    os.utime(md, (future, future))
    report2 = kn.sync_knowledge(kdir, collection=col, embedder=spy)
    assert "chinh_sach.md" in report2.unchanged and spy.passage_calls == 0


def test_modified_deleted_added_and_force_sync(indexed, embedder):
    kdir, col, first = indexed
    pdf_ids_before = set(col.get(where={"source_path": PDF_NAME}, include=[])["ids"])
    old_md_ids = set(col.get(where={"source_path": "chinh_sach.md"}, include=[])["ids"])
    assert len(old_md_ids) >= 2

    # Modify markdown -> fewer chunks -> stale chunks removed after upsert
    (kdir / "chinh_sach.md").write_text(
        "Sân bóng đóng cửa vào ngày Tết Nguyên Đán.", encoding="utf-8"
    )
    spy = CountingEmbedder(embedder)
    report = kn.sync_knowledge(kdir, collection=col, embedder=spy)
    assert report.updated == ["chinh_sach.md"] and PDF_NAME in report.unchanged
    assert spy.passages_embedded == 1
    assert report.chunks_deleted == len(old_md_ids) - 1
    assert (
        set(col.get(where={"source_path": PDF_NAME}, include=[])["ids"])
        == pdf_ids_before
    )

    # Add new file
    sub = kdir / "faq"
    sub.mkdir()
    (sub / "moi.md").write_text(
        "Có thể thanh toán bằng ví điện tử MoMo.", encoding="utf-8"
    )
    rep_add = kn.sync_knowledge(kdir, collection=col, embedder=embedder)
    assert rep_add.added == ["faq/moi.md"]

    # Delete file
    (kdir / "chinh_sach.md").unlink()
    rep_del = kn.sync_knowledge(kdir, collection=col, embedder=embedder)
    assert rep_del.deleted == ["chinh_sach.md"]
    assert col.get(where={"source_path": "chinh_sach.md"}, include=[])["ids"] == []

    # Force reindex keeps count deterministic
    count_before = col.count()
    rep_force = kn.sync_knowledge(kdir, collection=col, embedder=embedder, force=True)
    assert not rep_force.failed and col.count() == count_before


def test_safe_sync_preserves_old_data_when_upsert_fails(indexed, embedder, monkeypatch):
    kdir, col, _ = indexed
    before = col.get(where={"source_path": "chinh_sach.md"}, include=["documents"])
    assert len(before["ids"]) >= 2

    (kdir / "chinh_sach.md").write_text(
        "Nội dung thay đổi để kích hoạt reindex.", encoding="utf-8"
    )

    def boom(*args, **kwargs):
        raise RuntimeError("simulated disk error during upsert")

    from functions.knowledge.vector import sync as kn_sync

    monkeypatch.setattr(kn_sync, "_upsert_nodes", boom)
    report = kn.sync_knowledge(kdir, collection=col, embedder=embedder)
    assert "chinh_sach.md" in report.failed

    after = col.get(where={"source_path": "chinh_sach.md"}, include=["documents"])
    assert set(after["ids"]) == set(before["ids"])


def test_broken_file_and_missing_dir(kdir, collection, embedder, tmp_path):
    (kdir / "hong.pdf").write_bytes(b"not a pdf at all")
    report = kn.sync_knowledge(kdir, collection=collection, embedder=embedder)
    assert "hong.pdf" in report.failed
    assert sorted(report.added) == sorted([PDF_NAME, "chinh_sach.md"])

    with pytest.raises(kn.KnowledgeError):
        kn.sync_knowledge(tmp_path / "missing", collection=collection)


# --------------------------------------------------------------------------- #
# 4. Retrieval, Reranker toggle, Audience Fallback, OOS & Caching
# --------------------------------------------------------------------------- #
def test_retrieval_with_and_without_reranker(indexed, embedder, reranker):
    _, col, _ = indexed
    q = "Sân bị ngập nước vì mưa thì có được hoàn tiền không?"
    with_rr = kn.search_knowledge(
        q,
        top_k=3,
        hybrid=True,
        use_reranker=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    no_rr = kn.search_knowledge(
        q, top_k=3, hybrid=False, use_reranker=False, collection=col, embedder=embedder
    )
    assert (
        with_rr
        and with_rr[0]["source"] == "chinh_sach.md"
        and "ngập" in with_rr[0]["content"]
    )
    assert no_rr and no_rr[0]["source"] == "chinh_sach.md"
    assert [r["distance"] for r in no_rr] == sorted(r["distance"] for r in no_rr)
    assert 0.0 <= with_rr[0]["score"] <= 1.0


def test_hybrid_exact_code_and_where_filter(indexed, embedder, reranker):
    _, col, _ = indexed
    hits = kn.search_knowledge(
        "ZXQ-9917",
        top_k=3,
        hybrid=True,
        use_reranker=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    assert (
        hits
        and hits[0]["source"] == "chinh_sach.md"
        and "ZXQ-9917" in hits[0]["content"]
    )

    pdf_only = kn.search_knowledge(
        "quyền sở hữu trí tuệ",
        top_k=3,
        where={"file_type": "pdf"},
        hybrid=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    assert pdf_only and all(r["source"] == PDF_NAME for r in pdf_only)


def test_audience_fallback_when_filtered_search_is_empty(
    collection, embedder, reranker, tmp_path
):
    kdir = tmp_path / "aud_kb"
    kdir.mkdir()
    (kdir / "ĐIỀU KHOẢN SỬ DỤNG WEBSITE.md").write_text(
        "Điều 1. Giới thiệu website đặt sân thể thao trực tuyến.", encoding="utf-8"
    )
    (kdir / "ĐIỀU KHOẢN DỊCH VỤ DÀNH CHO CHỦ SÂN.md").write_text(
        "Điều 23. Đối soát và thanh toán cho Chủ sân.\n"
        "Chu kỳ đối soát thực hiện vào ngày 15 hàng tháng và thanh toán trong vòng 24 giờ.",
        encoding="utf-8",
    )
    kn.sync_knowledge(kdir, collection=collection, embedder=embedder)

    # Wrong audience="chung" should score below threshold on WEBSITE doc and fall back to all audiences -> finds CHU SAN doc
    hits = kn.search_knowledge(
        "Chu kỳ đối soát và thời hạn thanh toán cho chủ sân là bao lâu?",
        top_k=2,
        audience="chung",
        hybrid=True,
        use_reranker=True,
        collection=collection,
        embedder=embedder,
        reranker=reranker,
    )
    assert hits
    assert "CHỦ SÂN" in hits[0]["source"]
    assert "15 hàng tháng" in hits[0]["content"]


def test_out_of_scope_queries_filtered_by_reranker(indexed, embedder, reranker):
    _, col, _ = indexed
    for q in (
        "Công thức nấu phở bò truyền thống Hà Nội gồm những nguyên liệu gì?",
        "Đội tuyển nào vô địch World Cup bóng đá nam năm 2022?",
        "Hôm nay giá xăng RON 95 ở Hà Nội là bao nhiêu?",
    ):
        assert (
            kn.search_knowledge(
                q,
                top_k=4,
                hybrid=True,
                use_reranker=True,
                collection=col,
                embedder=embedder,
                reranker=reranker,
            )
            == []
        )


def test_section_expansion_avoids_n_plus_one_queries(
    indexed, embedder, reranker, monkeypatch
):
    _, col, _ = indexed
    # Warm BM25 + section cache once
    kn.search_knowledge(
        "điều khoản website",
        top_k=3,
        hybrid=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    get_calls = 0
    real_get = col.get

    def spy_get(*args, **kwargs):
        nonlocal get_calls
        get_calls += 1
        return real_get(*args, **kwargs)

    monkeypatch.setattr(col, "get", spy_get)
    hits = kn.search_knowledge(
        "bảo vệ dữ liệu cá nhân người dùng",
        top_k=3,
        hybrid=True,
        expand=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    assert hits
    # At most 1 batched col.get for BM25-only missing embeddings; ZERO per-hit section expansion queries
    assert get_calls <= 1


def test_format_context_sources_and_invalid_queries(
    indexed, collection, embedder, reranker
):
    _, col, _ = indexed
    results = kn.search_knowledge(
        "bảo vệ dữ liệu cá nhân",
        top_k=2,
        hybrid=True,
        collection=col,
        embedder=embedder,
        reranker=reranker,
    )
    assert kn.format_context(results, include_sources=True).startswith("[1] (")
    assert not kn.format_context(results, include_sources=False).startswith("[1] (")
    assert kn.format_sources(results).startswith("- ")

    with pytest.raises(ValueError):
        kn.search_knowledge("   ", collection=collection, embedder=embedder)
    with pytest.raises(ValueError):
        kn.search_knowledge("abc", top_k=0, collection=collection, embedder=embedder)
    assert kn.search_knowledge("abc", collection=collection, embedder=embedder) == []


def test_weak_collection_cache_releases_gc_objects(chroma):
    cache: kn._WeakCollectionCache[str] = kn._WeakCollectionCache()
    name = f"gc_{uuid.uuid4().hex[:8]}"
    col = chroma.get_or_create_collection(name=name)
    cache.set(col, "cached_value")
    assert cache.get(col) == "cached_value"
    col_id = id(col)
    del col
    chroma.delete_collection(name)
    gc.collect()
    assert col_id not in cache._data


def test_default_collection_is_chroma_client_singleton():
    import chroma_client

    assert kn._default_collection() is chroma_client.collection
    assert chroma_client.collection.name == "quanlydatsan_knowledge"


# --------------------------------------------------------------------------- #
# 6. HTML Table Preservation (LiteParse) & OCR Hash Cache
# --------------------------------------------------------------------------- #
def test_chunker_preserves_html_table_intact_and_repeats_header_when_split():
    short_table = (
        "BẢNG GIÁ SÂN\n"
        "<table>\n"
        "<tr><th>Khung giờ</th><th>Giá sân 7</th></tr>\n"
        "<tr><td>06:00 - 17:00</td><td>250.000</td></tr>\n"
        "<tr><td>17:00 - 22:00</td><td>400.000</td></tr>\n"
        "</table>"
    )
    chunks = ck.chunk_pages([{"page": 1, "text": short_table}], max_chars=900)
    assert len(chunks) == 1
    assert "<table>" in chunks[0].text and "</table>" in chunks[0].text
    assert chunks[0].text.count("<table>") == chunks[0].text.count("</table>")

    # Oversized table MUST split ONLY between <tr> rows and preserve <tr><th>...</th></tr> in every chunk
    header = "<tr><th>STT</th><th>Họ tên</th><th>Bộ phận</th><th>Tổng lương</th></tr>"
    body_rows = [
        f"<tr><td>{i}</td><td>Nhân viên số {i:02d} Nguyễn Văn An</td><td>Kỹ thuật vận hành sân</td><td>{10 + i}.500.000 đ</td></tr>"
        for i in range(1, 12)
    ]
    long_table = "<table>\n" + header + "\n" + "\n".join(body_rows) + "\n</table>"
    split_chunks = ck.chunk_pages([{"page": 1, "text": long_table}], max_chars=450)
    assert len(split_chunks) >= 2
    for ch in split_chunks:
        assert ch.text.startswith("<table>")
        assert ch.text.endswith("</table>")
        assert header in ch.text, "Header row <tr><th>...</th></tr> must be preserved on every chunk"
        assert ch.text.count("<tr") == ch.text.count("</tr>")


def test_ocr_hash_cache_avoids_reparsing_unchanged_image(tmp_path: Path, monkeypatch):
    from functions.knowledge import loaders

    img_file = tmp_path / "bang_luong.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-payload-v1")
    cache_dir = tmp_path / ".ocr_cache"

    calls = {"count": 0}

    class FakeResult:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeParser:
        def parse(self, path: Path) -> FakeResult:
            assert isinstance(path, Path)
            calls["count"] += 1
            return FakeResult(
                "<table>\n<tr><th>Tên</th><th>Lương</th></tr>\n<tr><td>An</td><td>15.000.000</td></tr>\n</table>"
            )

    monkeypatch.setattr(loaders, "get_ocr_parser", lambda: FakeParser())

    text1, hit1 = loaders._parse_with_ocr_cache(img_file, cache_dir=cache_dir)
    assert hit1 is False
    assert calls["count"] == 1
    assert "15.000.000" in text1

    # Second call with unchanged file must hit .ocr_cache without calling parser.parse again
    text2, hit2 = loaders._parse_with_ocr_cache(img_file, cache_dir=cache_dir)
    assert hit2 is True
    assert calls["count"] == 1
    assert text2 == text1

    # Modifying the image changes its SHA-256 hash and triggers fresh OCR
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-payload-v2")
    _, hit3 = loaders._parse_with_ocr_cache(img_file, cache_dir=cache_dir)
    assert hit3 is False
    assert calls["count"] == 2


def test_private_company_knowledge_is_strictly_admin_only(
    tmp_path: Path, collection, embedder, reranker
):
    import ai_model

    kdir = tmp_path / "knowledge"
    priv_dir = kdir / kn.PRIVATE_KNOWLEDGE_DIR_NAME
    priv_dir.mkdir(parents=True)
    (kdir / "public.md").write_text(MD_TEXT, encoding="utf-8")
    (priv_dir / "luong_noi_bo.md").write_text(
        "# Bảng lương nội bộ\n\n"
        "<table>\n"
        "<tr><th>Họ tên</th><th>Chức vụ</th><th>Tổng thu nhập</th></tr>\n"
        "<tr><td>Lê Hoàng Phúc</td><td>Trưởng phòng</td><td>17.500.000</td></tr>\n"
        "</table>\n",
        encoding="utf-8",
    )

    report = kn.sync_knowledge(kdir, collection=collection, embedder=embedder)
    assert "private_company_knowledge/luong_noi_bo.md" in report.added

    # Non-admin (default allow_private=False) MUST NEVER see private docs in vector OR hybrid search
    for hybrid_flag in (False, True):
        hits_default = kn.search_knowledge(
            "tổng thu nhập Lê Hoàng Phúc bảng lương nội bộ",
            top_k=5,
            hybrid=hybrid_flag,
            collection=collection,
            embedder=embedder,
            reranker=reranker,
        )
        assert all(not kn.is_private_source_path(h["source_path"]) for h in hits_default)
        assert all("17.500.000" not in h["content"] for h in hits_default)

        # Even explicitly passing audience="admin" without allow_private=True is denied
        hits_spoofed = kn.search_knowledge(
            "tổng thu nhập Lê Hoàng Phúc",
            top_k=5,
            audience="admin",
            allow_private=False,
            hybrid=hybrid_flag,
            collection=collection,
            embedder=embedder,
            reranker=reranker,
        )
        assert hits_spoofed == []

    # Admin (allow_private=True) CAN retrieve private docs cleanly
    hits_admin = kn.search_knowledge(
        "tổng thu nhập Lê Hoàng Phúc bảng lương nội bộ",
        top_k=3,
        allow_private=True,
        hybrid=True,
        collection=collection,
        embedder=embedder,
        reranker=reranker,
    )
    assert any(h["audience"] == "admin" and "17.500.000" in h["content"] for h in hits_admin)

    # Cache scope isolates admin from public/customer
    assert ai_model._get_cache_scope({"role": "admin"}) == "admin"
    assert ai_model._get_cache_scope(None) is None
    assert ai_model._get_cache_scope({"role": "customer", "customer_id": "KH001"}) is None
