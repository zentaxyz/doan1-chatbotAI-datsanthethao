import hashlib
import os
import unicodedata
from pathlib import Path
from typing import Any

# offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import fitz  # PyMuPDF
from chromadb.errors import ChromaError
from huggingface_hub.utils import logging as hf_logging
from llama_index.core import VectorStoreIndex
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import QueryBundle, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

from chroma_client import collection

try:
    from functions.chunker import chunk_pages, strip_heading
except ImportError:  # chạy trực tiếp khi file chunker.py nằm cùng thư mục
    from chunker import chunk_pages, strip_heading

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

# Các lỗi có thể gặp khi ghi/đọc ChromaDB hoặc chạy model; chỉ bắt đúng những lỗi này.
STORE_ERRORS = (ChromaError, OSError, RuntimeError, ValueError)
RERANK_ERRORS = (OSError, RuntimeError, ValueError)


class E5Embedding(BaseEmbedding):
    """Adapter để LlamaIndex dùng model SentenceTransformer cục bộ.."""

    _model: SentenceTransformer = PrivateAttr()
    _batch_size: int = PrivateAttr(default=32)
    _query_prefix: str = PrivateAttr(default="query: ")
    _passage_prefix: str = PrivateAttr(default="passage: ")

    def __init__(
        self,
        model_path: Path,
        batch_size: int = 32,
        model_name: str = "intfloat/multilingual-e5-small",
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        **kwargs: Any,
    ):
        super().__init__(
            model_name=model_name,
            embed_batch_size=batch_size,
            **kwargs,
        )
        self._model = SentenceTransformer(
            str(model_path),
            local_files_only=True,
        )
        self._batch_size = batch_size
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix

    @classmethod
    def class_name(cls) -> str:
        return "local_multilingual_e5_small"

    def _get_query_embedding(self, query: str) -> list[float]:
        vector = self._model.encode(
            [f"{self._query_prefix}{query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()

    def _get_text_embedding(self, text: str) -> list[float]:
        vector = self._model.encode(
            [f"{self._passage_prefix}{text}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        passages = [f"{self._passage_prefix}{text}" for text in texts]
        vectors = self._model.encode(
            passages,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


class Knowledge:
    CHUNK_MAX_CHARS = 900
    # Đổi giá trị này mỗi khi sửa cách chia chunk / metadata để tự động index lại.
    CHUNK_VERSION = "chunk-v3"
    # Embedding/index
    EMBEDDING_DIR_NAME = "multilingual-e5-small"
    EMBEDDING_BATCH_SIZE = 32
    INSERT_BATCH_SIZE = 64
    SUPPORTED_EXTENSIONS = frozenset({".txt", ".pdf"})
    PRUNE_DELETED_FILES = True
    # xóa khỏi index các file đã bị xóa khỏi thư mục knowledge
    # Chỉ các key này được đưa vào văn bản dùng để tạo embedding. Mọi metadata
    # khác (hash, số chunk, số trang...) bị loại để không làm nhiễu vector.
    EMBED_METADATA_KEYS = ("doc_title",)
    AUDIENCE_RULES = (("CHỦ SÂN", "chu_san"), ("KHÁCH HÀNG", "khach_hang"))
    DEFAULT_AUDIENCE = "chung"

    # testing rerank dont do anything to this
    RERANKER_DIR_NAME = "bge-reranker-v2-m3"  # trong thư mục models/, có thể bỏ qua
    RETRIEVE_K = 20  # số chunk lấy ra trước khi rerank
    MIN_SIMILARITY = None  # ngưỡng cosine, chỉ đặt khi chắc collection dùng cosine
    MIN_RERANK_SCORE = None  # ngưỡng điểm rerank, hãy đo bằng debug=True rồi mới đặt
    MAX_SECTION_CHARS = 3500  # Điều dài hơn mức này chỉ lấy chunk trúng và hai chunk kề
    MAX_CONTEXT_CHARS = 9000  # tổng độ dài văn bản trả về cho model

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.knowledge_dir = self.base_dir / "knowledge"
        self.model_path = self.base_dir / "models" / self.EMBEDDING_DIR_NAME
        self.collection = collection
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.index_signature = (
            f"{self.CHUNK_VERSION}|{self.CHUNK_MAX_CHARS}|{self.EMBEDDING_DIR_NAME}"
        )

        print("Loading local embedding model...")
        self.embed_model = E5Embedding(
            model_path=self.model_path,
            batch_size=self.EMBEDDING_BATCH_SIZE,
        )
        print("Embedding model loaded!")

        self.vector_store = ChromaVectorStore(chroma_collection=self.collection)
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            embed_model=self.embed_model,
        )

        self.reranker = self._load_reranker()

    def _load_reranker(self):
        reranker_path = self.base_dir / "models" / self.RERANKER_DIR_NAME
        if not reranker_path.is_dir():
            print(f"Reranker not found at {reranker_path}; searching without rerank.")
            return None
        try:
            from llama_index.core.postprocessor import SentenceTransformerRerank

            print("Loading reranker...")
            reranker = SentenceTransformerRerank(
                model=str(reranker_path),
                top_n=self.RETRIEVE_K,
            )
            print("Reranker loaded!")
            return reranker
        except (
            ImportError,
            *RERANK_ERRORS,
        ) as error:  # vẫn chạy được khi không có rerank
            print(f"Could not load reranker ({error}); searching without rerank.")
            return None

    # 1. Đọc tài liệu PDF/TXT
    def read_pdf(self, file_path: Path):
        pages = []
        with fitz.open(file_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(
                        {
                            "text": text,
                            "page": page_number,
                        }
                    )
        return pages

    def read_document(self, file_path: Path):
        extension = file_path.suffix.lower()
        if extension == ".pdf":
            return self.read_pdf(file_path)
        if extension == ".txt":
            text = file_path.read_text(encoding="utf-8").strip()
            return [{"text": text, "page": None}] if text else []
        return []

    # 2. Kiểm tra tài liệu có thay đổi hay không
    @staticmethod
    def calculate_file_hash(file_path: Path) -> str:
        file_hash = hashlib.sha256()
        with file_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                file_hash.update(block)
        return file_hash.hexdigest()

    def get_indexed_source(self, source: str):
        result = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        return result.get("ids", []), result.get("metadatas", [])

    # 3. Tạo node cho LlamaIndex
    def detect_audience(self, source: str) -> str:
        name = unicodedata.normalize("NFC", source).upper()
        for keyword, label in self.AUDIENCE_RULES:
            if keyword in name:
                return label
        return self.DEFAULT_AUDIENCE

    def build_nodes(self, source: str, file_path: Path, chunks, current_hash: str):
        # ID gồm cả chữ ký index nên node mới không bao giờ trùng ID node cũ.
        id_tag = hashlib.sha256(current_hash.encode("utf-8")).hexdigest()[:12]
        doc_title = unicodedata.normalize("NFC", Path(source).stem)
        audience = self.detect_audience(source)

        nodes = []
        for chunk in chunks:
            metadata = {
                "source": source,
                "doc_title": doc_title,
                "audience": audience,
                "file_type": file_path.suffix.lower(),
                "file_hash": current_hash,
                "chunk": chunk.chunk,
                "section": chunk.section,
                "part": chunk.part,
                "parts": chunk.parts,
                "article": chunk.article,
                "chapter": chunk.chapter,
            }

            if chunk.page is not None:
                metadata["page"] = chunk.page

            if chunk.page_end is not None:
                metadata["page_end"] = chunk.page_end

            nodes.append(
                TextNode(
                    id_=f"{source}__{chunk.chunk}__{id_tag}",
                    text=chunk.text,
                    metadata=metadata,
                    # Mặc định LlamaIndex nhét TOÀN BỘ metadata (kể cả file_hash)
                    # vào văn bản đem đi embedding. Chỉ giữ lại key thật sự có ích.
                    excluded_embed_metadata_keys=[
                        key for key in metadata if key not in self.EMBED_METADATA_KEYS
                    ],
                    excluded_llm_metadata_keys=list(metadata),
                )
            )

        return nodes

    # 4. Index tài liệu bằng LlamaIndex + ChromaDB
    def index_knowledge(self):
        """Chỉ index tài liệu mới hoặc tài liệu đã thay đổi."""
        files = sorted(
            file_path
            for file_path in self.knowledge_dir.iterdir()
            if file_path.is_file()
            and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
        if not files:
            print("No TXT/PDF files found in the knowledge folder.")
            return

        indexed_count = 0
        skipped_count = 0
        failed_count = 0

        for file_path in files:
            source = file_path.name
            print(f"\nChecking: {source}")
            try:
                file_hash = self.calculate_file_hash(file_path)
            except OSError as error:
                print(f"  Could not calculate file hash: {error}")
                failed_count += 1
                continue

            current_hash = f"{self.index_signature}|{file_hash}"
            old_ids, old_metadatas = self.get_indexed_source(source)

            if (
                old_ids
                and len(old_ids) == len(old_metadatas)
                and all(
                    metadata is not None and metadata.get("file_hash") == current_hash
                    for metadata in old_metadatas
                )
            ):
                print("  Unchanged; skipping.")
                skipped_count += 1
                continue

            try:
                pages = self.read_document(file_path)
            except (OSError, UnicodeDecodeError, fitz.FileDataError) as error:
                print(f"  Could not read {source}: {error}")
                failed_count += 1
                continue

            chunks = chunk_pages(pages, max_chars=self.CHUNK_MAX_CHARS)

            # Không xóa dữ liệu cũ nếu PDF không trích xuất được chữ.
            # Điều này tránh mất dữ liệu khi gặp PDF scan chưa có OCR.
            if not chunks:
                print("  No extractable text; keeping existing indexed data.")
                failed_count += 1
                continue

            nodes = self.build_nodes(source, file_path, chunks, current_hash)
            new_ids = [node.node_id for node in nodes]
            sections = len({chunk.section for chunk in chunks})

            try:
                print(
                    f"  Adding {len(nodes)} chunks "
                    f"({sections} section(s)) through LlamaIndex..."
                )

                # LlamaIndex gọi E5Embedding để tạo vector rồi ghi vào ChromaDB.
                for start in range(0, len(nodes), self.INSERT_BATCH_SIZE):
                    self.index.insert_nodes(
                        nodes[start : start + self.INSERT_BATCH_SIZE]
                    )

                new_id_set = set(new_ids)
                stale_ids = [old_id for old_id in old_ids if old_id not in new_id_set]
                if stale_ids:
                    self.collection.delete(ids=stale_ids)
                print(f"  Indexed {len(nodes)} chunks from {source}.")
                indexed_count += 1

            except STORE_ERRORS as error:
                print(f"  Could not index {source}: {error}")

                try:
                    self.collection.delete(
                        ids=[i for i in new_ids if i not in set(old_ids)]
                    )
                except STORE_ERRORS as rollback_error:
                    print(f"  Rollback failed: {rollback_error}")

                failed_count += 1

        if self.PRUNE_DELETED_FILES:
            self.prune_deleted_sources({file_path.name for file_path in files})

        print(
            "\nIndexing finished: "
            f"{indexed_count} file(s) indexed/updated, "
            f"{skipped_count} unchanged file(s) skipped, "
            f"{failed_count} file(s) failed."
        )

    def prune_deleted_sources(self, current_sources: set[str]):
        """Xóa khỏi index các chunk của file không còn trong thư mục knowledge."""
        data = self.collection.get(include=["metadatas"])
        ids = data.get("ids") or []
        metadatas = data.get("metadatas") or []

        stale_ids = []
        stale_sources = set()

        for chunk_id, metadata in zip(ids, metadatas):
            # Chỉ đụng vào chunk do chính bộ index này tạo (có file_hash).
            if (
                metadata
                and metadata.get("file_hash")
                and metadata.get("source") not in current_sources
            ):
                stale_ids.append(chunk_id)
                stale_sources.add(metadata.get("source"))

        if stale_ids:
            self.collection.delete(ids=stale_ids)
            print(
                f"\nRemoved {len(stale_ids)} chunk(s) of deleted file(s): "
                f"{', '.join(sorted(str(s) for s in stale_sources))}"
            )

    # 5. Tìm kiếm: retrieve -> (cutoff) -> rerank -> gộp theo Điều
    @staticmethod
    def _page_label(page, page_end) -> str | None:
        if page is None:
            return None

        if page_end is None or page_end == page:
            return str(page)

        return f"{page}-{page_end}"

    def expand_section(self, node):
        """Lấy cả Điều chứa chunk trúng (small-to-big).
        Trả về (text, page, page_end) hoặc None nếu không lấy được.
        """
        metadata = node.metadata or {}
        source = metadata.get("source")
        section = metadata.get("section")
        heading = metadata.get("article", "")
        hit_part = metadata.get("part", 0)

        if source is None or section is None:
            return None

        try:
            data = self.collection.get(
                where={"$and": [{"source": source}, {"section": section}]},
                include=["documents", "metadatas"],
            )
        except STORE_ERRORS as error:
            print(f"Could not expand section: {error}")
            return None

        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        parts = sorted(
            (
                (meta.get("part", 0), document, meta)
                for document, meta in zip(documents, metadatas)
                if document and meta
            ),
            key=lambda entry: entry[0],
        )

        if not parts:
            return None

        def join_parts(selected):
            texts = [selected[0][1]] + [
                strip_heading(document, heading) for _, document, _ in selected[1:]
            ]
            return "\n".join(texts)

        selected = parts
        text = join_parts(selected)

        # Điều quá dài: chỉ lấy chunk trúng cùng chunk liền trước và liền sau.
        if len(text) > self.MAX_SECTION_CHARS:
            hit_index = next(
                (i for i, (part, _, _) in enumerate(parts) if part == hit_part), 0
            )
            selected = parts[max(hit_index - 1, 0) : hit_index + 2]
            text = join_parts(selected)

        starts = [m.get("page") for _, _, m in selected if m.get("page") is not None]
        ends = [
            m.get("page_end", m.get("page"))
            for _, _, m in selected
            if m.get("page_end", m.get("page")) is not None
        ]

        page = min(starts) if starts else None
        page_end = max(ends) if ends else page

        return text, page, page_end

    def search_knowledge(
        self,
        question: str,
        top_k: int = 5,
        audience: str | None = None,
        debug: bool = False,
    ):
        """Trả về tối đa top_k Điều/đoạn phù hợp, kèm tên file và số trang.

        audience: "chu_san" | "khach_hang" | "chung" để chỉ tìm trong nhóm tài liệu đó.
        Mặc định None (không lọc) vì câu hỏi của khách hàng vẫn có thể nhắc tới chủ sân.
        """

        if not question or not question.strip() or top_k <= 0:
            return []

        if self.collection.count() == 0:
            return []

        retriever_kwargs = {"similarity_top_k": max(self.RETRIEVE_K, top_k)}

        if audience:
            from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

            retriever_kwargs["filters"] = MetadataFilters(
                filters=[MetadataFilter(key="audience", value=audience)]
            )

        nodes = self.index.as_retriever(**retriever_kwargs).retrieve(question)

        if self.MIN_SIMILARITY is not None:
            nodes = [n for n in nodes if (n.score or 0.0) >= self.MIN_SIMILARITY]

        if not nodes:
            return []

        similarities = {item.node.node_id: item.score for item in nodes}

        if self.reranker is not None:
            try:
                nodes = self.reranker.postprocess_nodes(
                    nodes, query_bundle=QueryBundle(question)
                )
            except RERANK_ERRORS as error:
                print(f"Rerank failed ({error}); using vector order.")

            if self.MIN_RERANK_SCORE is not None:
                nodes = [n for n in nodes if (n.score or 0.0) >= self.MIN_RERANK_SCORE]

        if debug:
            for item in nodes:
                meta = item.node.metadata or {}
                print(
                    f"  [debug] score={item.score} "
                    f"sim={similarities.get(item.node.node_id)} "
                    f"{meta.get('source')} p{meta.get('page')} "
                    f"| {meta.get('article')} (part {meta.get('part')})"
                )

        answers = []
        seen = set()
        total_chars = 0

        for item in nodes:
            node = item.node
            metadata = node.metadata or {}
            source = metadata.get("source", "Unknown")
            section = metadata.get("section")

            # Nhiều chunk cùng một Điều chỉ trả về một lần (chunk điểm cao nhất).
            key = (source, section) if section is not None else ("node", node.node_id)
            if key in seen:
                continue
            seen.add(key)

            expanded = self.expand_section(node)
            if expanded is None:
                text = node.text
                page = metadata.get("page")
                page_end = metadata.get("page_end", page)
            else:
                text, page, page_end = expanded

            # Vượt ngân sách context: thử lại với riêng chunk trúng, vẫn vượt thì dừng.
            if answers and total_chars + len(text) > self.MAX_CONTEXT_CHARS:
                text = node.text
                page = metadata.get("page")
                page_end = metadata.get("page_end", page)

                if total_chars + len(text) > self.MAX_CONTEXT_CHARS:
                    break

            total_chars += len(text)
            similarity = similarities.get(node.node_id)

            answers.append(
                {
                    "text": text,
                    "source": source,
                    "page": page,
                    "page_end": page_end,
                    "page_label": self._page_label(page, page_end),
                    "article": metadata.get("article", ""),
                    "chunk": metadata.get("chunk"),
                    # score: điểm rerank nếu có rerank, ngược lại là điểm vector.
                    "score": item.score,
                    "similarity": similarity,
                    "distance": 1.0 - similarity if similarity is not None else None,
                }
            )

            if len(answers) >= top_k:
                break

        return answers


if __name__ == "__main__":
    knowledge = Knowledge()
    knowledge.index_knowledge()

    test_questions = [
        "Điều kiện để đăng ký tài khoản AloBooking là gì?",
        "Khách hàng cần cung cấp những thông tin gì khi đăng ký tài khoản?",
        "Quy trình đăng ký tài khoản trên nền tảng như thế nào?",
    ]

    for question in test_questions:
        print("\n" + "=" * 70)
        print("QUESTION:", question)

        results = knowledge.search_knowledge(question, top_k=3, debug=True)

        for result in results:
            print("-" * 70)
            print("Source:", result["source"])
            print("Page:", result.get("page_label"))
            print("Article:", result.get("article"))
            print("Score:", result.get("score"))
            print("Similarity:", result.get("similarity"))
            print("Content:", result["text"][:400])
