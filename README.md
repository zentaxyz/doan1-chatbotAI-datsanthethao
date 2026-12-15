# Chatbot AI Đặt Sân Thể Thao — RAG & SQL Router

Trợ lý ảo AI cho nền tảng đặt sân thể thao (**ALObooking.com**), kết hợp định tuyến thông minh giữa **RAG** (tra cứu tài liệu điều khoản, chính sách PDF) và **Read-only SQL Tool Calling** (tra cứu sân bãi, vé tháng, lịch trống, phiếu đặt, hồ sơ khách hàng theo phân quyền), đi kèm tầng **Hybrid Response Cache** trên Redis 8.

> **Bắt đầu nhanh:** Nếu bạn mới tải dự án từ GitHub về máy, hãy xem chi tiết từng bước cài đặt và khởi chạy tại **[huongdan.md](./huongdan.md)**.

---

## 1. Kiến trúc & Luồng hoạt động

```mermaid
flowchart TD
    U["Người dùng (Khách / Khách hàng / Nhân viên)"] --> R["AI Router & Hội thoại nhiều lượt (ai_model.py)"]
    R --> C{"Hybrid Redis Cache (L1 Exact / L2 Semantic)"}
    C -- "Cache Hit (Câu hỏi chính sách)" --> A["Trả lời kèm Nguồn trích dẫn"]
    C -- "Cache Miss / Truy vấn dữ liệu động" --> LLM["Ollama LLM (qwen3:4b-instruct)"]

    LLM --> T["Bộ thực thi & Kiểm soát phân quyền (tools/tool_executor.py)"]

    T -- "search_knowledge" --> RAG["RAG Engine (ChromaDB + ONNX E5 + BM25 + Jina Reranker)"]
    T -- "search_fields / get_bookings / search_customer" --> SQL["SQLite Readonly Layer (v_ai_* Views + Authorizer)"]

    RAG --> LLM
    SQL --> LLM
    LLM --> A
```

---

## 2. Các thành phần cốt lõi

### A. Định tuyến thông minh & Hội thoại nhiều lượt (`ai_model.py`)
- Tự động phân tích ý định người dùng để chọn đúng công cụ:
  - Câu hỏi về **quy định, chính sách chung** -> gọi `search_knowledge`.
  - Câu hỏi về **dữ liệu thực tế** (danh sách sân, giá giờ, vé tháng, sự kiện, lịch trống, phiếu đặt, thông tin khách) -> gọi nhóm SQL Tools.
  - Câu hỏi **kết hợp cả chính sách lẫn dữ liệu sân** -> gọi đồng thời cả RAG và SQL trong cùng một lượt.
- Hỗ trợ hội thoại nhiều lượt (giữ ngữ cảnh mã sân, mã phiếu, tự gọi lại tool khi người dùng đổi ngày/đổi sân).

### B. RAG Engine Tiếng Việt tối ưu cho CPU
- **Chunking theo cấu trúc văn bản pháp lý:** Tự động lọc bỏ header/footer và số trang lặp lại của PDF, chuẩn hóa Unicode tiếng Việt (NFC), cắt đoạn theo *Chương / Điều / Khoản / điểm* sao cho mỗi đoạn luôn giữ tiêu đề Điều và số trang gốc.
- **Hybrid Retrieval & Reranking chạy 100% CPU ONNX:**
  - **Embedding:** `intfloat/multilingual-e5-small` (INT8 ONNX, 384 chiều) lưu trữ trên **ChromaDB**.
  - **Lexical Search:** Kết hợp `bm25s` và hợp nhất kết quả bằng thuật toán **Reciprocal Rank Fusion (RRF)**.
  - **Cross-Encoder Reranker:** Chấm điểm và xếp hạng lại bằng `jinaai/jina-reranker-v2-base-multilingual` (INT8 ONNX), mở rộng ngữ cảnh trọn vẹn theo mục/Điều và tự động đính kèm nguồn tài liệu.

### C. Tầng SQLite Chỉ Đọc & Bảo Mật Phân Quyền 
- **Bảo mật cấp độ kết nối CSDL:**
  - Kết nối SQLite qua URI chỉ đọc
  - Đăng ký `sqlite3.set_authorizer` chặn cứng mọi thao tác ghi/sửa/xóa ở tầng driver.
  - Chỉ truy vấn qua hệ thống 8 View an toàn và 100% truy vấn tham số hóa chống SQL Injection.
- **Kiểm soát quyền truy cập (RBAC) do hệ thống áp đặt (LLM không thể tự ghi đè):**
  - **Khách vãng lai:** Xem danh sách sân, loại sân, giá, dịch vụ, nội quy riêng của sân, vé tháng, sự kiện và kiểm tra lịch trống.
  - **Khách hàng:** Quyền khách vãng lai + xem hồ sơ, lịch sử phiếu đặt và thống kê chi tiêu của **chính mình**.
  - **Nhân viên / Quản trị:** Tra cứu hồ sơ khách hàng, phiếu đặt và thống kê toàn hệ thống.

### D. Hybrid Response Cache (`cache/`)
- Kết hợp **L1 Exact Cache** (khớp chính xác câu hỏi chuẩn hóa) và **L2 Semantic Vector Cache** (tìm kiếm tương đồng ngữ nghĩa trên Redis 8 Vector Search).
- Chỉ cache các phản hồi tra cứu kiến thức tĩnh (`search_knowledge`), không cache dữ liệu động hoặc dữ liệu cá nhân từ SQL.
- Tích hợp **Circuit Breaker**: Tự động bỏ qua cache mà không gây gián đoạn chatbot nếu Redis chưa được bật.

---

## 3. Công nghệ sử dụng (Tech Stack)

| Thành phần | Công nghệ / Mô hình |
| :--- | :--- |
| **Ngôn ngữ & Quản lý gói** | Python 3.13+, `uv` |
| **LLM & Tool Calling** | Ollama (`qwen3:4b-instruct`) |
| **RAG Framework & Vector DB** | LlamaIndex Core, ChromaDB (Persistent local) |
| **Embedding & Reranker** | FastEmbed / ONNX Runtime (`multilingual-e5-small-int8`, `jina-reranker-v2-base-multilingual-int8`) |
| **Keyword Search & PDF Parser** | `bm25s`, PyMuPDF (`fitz`) / `pypdf` |
| **Cơ sở dữ liệu quan hệ** | SQLite 3 (Read-only URI + Authorizer + Indexed Views) |
| **Bộ nhớ đệm (Tùy chọn)** | Redis 8+ (RediSearch Vector Index) |

---

## 4. Danh sách Công cụ (AI Tools)

| Tên Tool | Chức năng chính | Yêu cầu quyền |
| :--- | :--- | :--- |
| `search_knowledge` | Tra cứu điều khoản, chính sách chung của nền tảng (hoàn tiền, hủy lịch, đặt cọc, đối soát...) | Công khai |
| `search_fields` | Tìm sân, xem loại sân (`field_types`), nội quy sân, vé tháng (`passes`), sự kiện (`events`) | Công khai |
| `get_bookings` | Kiểm tra lịch trống (`availability`), xem lịch sử đặt (`history`), chi tiết phiếu (`detail`), thống kê (`stats`) | Công khai (`availability`) / Đăng nhập (còn lại) |
| `search_customer` | Xem hồ sơ khách hàng theo mã, tên hoặc số điện thoại | Đăng nhập (`customer` chỉ xem chính mình; `staff` tra cứu toàn bộ) |

---

## 5. Cấu trúc thư mục dự án

```text
.
├── ai_model.py              # Điểm vào chính: LLM Router, quản lý hội thoại nhiều lượt & CLI
├── database.py              # Kết nối SQLite chỉ đọc, Authorizer bảo mật & khởi tạo 8 View v_ai_*
├── chroma_client.py         # Khởi tạo kết nối ChromaDB local
├── Database/
│   ├── quanlydatsan.db      # Cơ sở dữ liệu SQLite (dữ liệu mẫu quản lý đặt sân)
│   └── chroma/              # Dữ liệu Vector DB (sinh tự động khi chạy lệnh sync)
├── knowledge/               # Tài liệu PDF/Markdown/TXT gốc dùng để nạp vào RAG
├── models/                  # Cache mô hình ONNX (tự động tải về ở lần chạy đầu tiên)
├── functions/
│   ├── chunker.py           # Bộ chia chunk tài liệu theo Chương / Điều / Khoản / điểm
│   ├── sql_queries.py       # Truy vấn SQLite chỉ đọc tối ưu B-tree index
│   └── knowledge/           # Pipeline RAG: ONNX Embedding, Reranker, BM25, đồng bộ Chroma
├── tools/
│   ├── tool_definitions.py  # JSON Schema khai báo công cụ cho LLM
│   └── tool_executor.py     # Bộ thực thi tool, chuẩn hóa tham số & kiểm tra phân quyền
├── cache/
│   ├── config.py            # Quản lý cấu hình biến môi trường cho Cache
│   └── hybrid_cache.py      # Redis 8 Hybrid Cache (L1 Exact + L2 Semantic + Circuit Breaker)
├── .env.example             # Mẫu cấu hình biến môi trường
├── pyproject.toml           # Cấu hình dự án và danh sách thư viện Python
└── huongdan.md              # Tài liệu hướng dẫn cài đặt & chạy chi tiết cho người mới
```

---

## 6. Tích hợp vào Backend Web / API

Module `ai_model.py` cung cấp sẵn hàm Python để nhúng trực tiếp vào FastAPI, Flask hoặc Django.

---
