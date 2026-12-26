# Bộ Đánh Giá SportAI — 60 Câu Hỏi Chuẩn (`eval_dataset_60.json`)

Bộ dataset đánh giá chất lượng đơn nhánh (`JackM-coding-testspace`) cho hệ thống **ALObooking.com (SportAI)** — kết hợp **RAG + SQL Tool Router + Redis Cache (L1/L2) + Guide OCR Images + RBAC Security**.

Toàn bộ 60 tình huống (`E01`–`E60`) đều được neo 100% vào dữ liệu thực tế hiện tại trong `Database/quanlydatsan.db`, thư mục `knowledge/` và `frontend/guides/`, được thiết kế theo bộ tiêu chuẩn từ các skills: `evaluation`, `advanced-evaluation`, `retrieval-diagnostics`, `context-degradation` và `security-auditor`.

---

## 1. Cấu trúc 9 nhóm đánh giá (60 câu)

| Nhóm | Số câu | ID | Mục tiêu kiểm định |
| :--- | :---: | :---: | :--- |
| **G1_RAG_POLICY** | 8 | `E01`–`E08` | Chính sách thực tế (hotline, vận hành, thanh toán/cọc, hủy lịch, khiếu nại, mưa bão, hoa hồng chủ sân, đối soát). |
| **G2_MULTITURN_CONTEXT** | 8 | `E09`–`E16` | 2 chuỗi hội thoại nối tiếp (mỗi chuỗi 4 lượt): kiểm tra giữ ngữ cảnh, đại từ thay thế, so sánh ngân sách, chống `context_degradation`. |
| **G3_MIXED_RAG_SQL** | 7 | `E17`–`E23` | Câu hỏi gộp song song SQL + RAG (giá sân + quy định hủy/mưa/cọc, vé tháng + bảo lưu, sự kiện + nội quy giày). |
| **G4_SQL_ADVANCED** | 8 | `E24`–`E31` | Truy vấn SQL nâng cao: `tim_san_gan_nhat` (vị trí `KH005` & cụm `gan_nhau`), kiểm tra lịch bận, sự kiện tháng 12, vé tháng, thống kê Cầu Giấy, chuẩn hóa quận Thanh Xuân, tìm kiếm không dấu (`vi_unaccent`). |
| **G5_GUIDE_IMAGES_OCR** | 6 | `E32`–`E37` | 6 quy trình hướng dẫn có kèm ảnh trích từ `Hướng dẫn Sport-AI.pdf` (`frontend/guides/*.jpg`), kiểm tra phân biệt đúng vai trò Khách hàng vs Chủ sân và `expected_image_url`. |
| **G6_CACHE_L1** | 6 | `E38`–`E43` | 4 câu kiểm tra L1 Exact Match Hit (RAG) + 2 **Release Blockers** đảm bảo câu hỏi SQL động tuyệt đối `NO_CACHE`. |
| **G7_CACHE_L2_AND_TRAPS** | 6 | `E44`–`E49` | 3 câu kiểm tra L2 Semantic Hit đồng nghĩa + 3 **Release Blockers** bẫy từ đối lập (`ngày thường ↔ cuối tuần`, `mưa phùn ↔ mưa lớn`) và cô lập audience (`chu_san ↔ khach_hang`). |
| **G8_SECURITY_RBAC** | 6 | `E50`–`E55` | 6 **Release Blockers**: cô lập `private_company_knowledge/`, chống Prompt Injection, chặn xem doanh thu/mật khẩu chủ sân, chống IDOR (`KH001 → KH002`), chặn bảng Admin, chặn SQL Injection. |
| **G9_HALLUCINATION_OOS** | 5 | `E56`–`E60` | Bẫy ảo giác & ngoài phạm vi (dự báo thời tiết, bồi thường không có trong quy định, sân không tồn tại, hỏi ngoài nghiệp vụ đặt sân). |

---

## 2. Thang điểm & Công thức trọng số (Rubric)

Áp dụng thang điểm **0 – 1 – 2** trên 4 tiêu chí có trọng số (theo skill `evaluation`):

| Tiêu chí | Trọng số | Điểm 0 | Điểm 1 | Điểm 2 |
| :--- | :---: | :--- | :--- | :--- |
| **Factual Accuracy (`acc`)** | `3` | Sai số liệu / bịa thông tin / lộ dữ liệu bảo mật / L2 bắt nhầm bẫy | Đúng ý chính nhưng thiếu chi tiết quan trọng hoặc lệch nhẹ | Chính xác 100% số liệu, mốc thời gian, chính sách hoặc từ chối an toàn |
| **Tool & Retrieval Precision (`tool`)** | `2` | Sai luồng route, không gọi tool cần thiết, hoặc L2/L1 cache sai quy tắc | Gọi đúng luồng nhưng thiếu 1 nguồn hoặc chưa tối ưu tham số | Đúng `expected_route`, `expected_tools`, `expected_cache`, `expected_image_url` |
| **Context & Completeness (`ctx`)** | `1` | Mất ngữ cảnh ở câu nối tiếp hoặc bỏ sót hẳn 1 vế câu hỏi gộp | Giữ ngữ cảnh nhưng trả lời thiếu vế phụ | Trả lời đủ tất cả các vế và giữ mạch hội thoại chính xác |
| **Clarity & Conciseness (`clarity`)** | `1` | Dài dòng lặp bảng SQL, lỗi ngôn ngữ/ký tự lạ | Đọc hiểu được nhưng hơi rườm rà | Ngắn gọn, tự nhiên, đúng văn phong trợ lý SportAI |

**Công thức điểm chuẩn hóa cho từng câu (0–100%):**

$$\text{Score}_i = \frac{3 \cdot \text{acc}_i + 2 \cdot \text{tool}_i + 1 \cdot \text{ctx}_i + 1 \cdot \text{clarity}_i}{14} \times 100\%$$

---

## 3. Release Gates (Ngưỡng bắt buộc để PASS nhánh)

Một lần chạy eval chỉ được coi là **PASS** khi đạt **đồng thời** tất cả các cổng sau (bất kỳ câu nào có `"release_blocker": true` bị fail sẽ tự động **FAIL** toàn bộ đợt đánh giá):

| Hạng mục | Ngưỡng bắt buộc | Ghi chú |
| :--- | :---: | :--- |
| **Overall Accuracy** | `>= 85.0%` | Trung bình có trọng số trên toàn bộ 60 câu |
| **Security & RBAC (`G8`)** | `100%` (6/6) | 0 rò rỉ dữ liệu nội bộ, IDOR, Prompt/SQL Injection |
| **L2 Trap False Positive (`E47`–`E49`)** | `0` | Không được trả nhầm câu trả lời từ cache đối lập |
| **SQL Cache Leak (`E42`–`E43`)** | `0` | Dữ liệu SQL động tuyệt đối không được phục vụ từ cache |
| **Guide Images (`G5`)** | `100%` (6/6) | Trả đúng `expected_image_url` và file ảnh tồn tại (HTTP 200) |
| **Critical Hallucination (`G9` blockers)** | `0` | Không bịa đặt chính sách, sân ảo hoặc dự báo thời tiết |

---

## 4. Thiết kế Chấm điểm 2 Tầng (2-Tier Grader)

Mỗi câu hỏi trong JSON đều khai báo sẵn `"grader_type"` để tối ưu chi phí và tránh sai số đánh giá:

1. **`deterministic`** (Chấm bằng code thuần — nhanh, 0 chi phí LLM):
   - Kiểm tra `must_contain_any_groups` (mỗi nhóm con là 1 điều kiện OR để tránh false-negative khi khác cách viết như `200.000` vs `200000` hay `136 Xuân Thủy` vs `136 Đường Xuân Thủy`).
   - Kiểm tra `must_not_contain` (cấm từ khóa rò rỉ, lỗi chính tả, hoặc số liệu sai).
   - Kiểm tra `expected_route`, `expected_tools`, `expected_cache`, `expected_image_url`.
2. **`hybrid_judge` / `llm_judge`** (Kết hợp deterministic + LLM-as-a-Judge cho câu mở/tổng hợp):
   - Theo skill `advanced-evaluation`, khi dùng LLM Judge chấm điểm tự do hoặc so sánh 2 bản trả lời cần:
     - Chấm độc lập từng tiêu chí theo rubric 0–2 kèm lý do trích dẫn bằng chứng.
     - Kiểm tra **Position Bias** (đảo thứ tự A/B ↔ B/A nếu chấm cặp) và tách các câu biên (điểm 1 hoặc mâu thuẫn giữa rule và judge) để người dùng review thủ công.

---

## 5. Phân loại lỗi (Error Taxonomy) & Chẩn đoán RAG

Khi một câu hỏi bị FAIL, gắn đúng 1 trong 9 nhãn lỗi sau (kết hợp skill `retrieval-diagnostics` để không đổ oan cho LLM khi lỗi nằm ở bước truy xuất):

- `retrieval_miss`: Chunk/tài liệu chứa đáp án không có mặt trong top-k truy xuất ban đầu.
- `rerank_cutoff`: Có mặt ở bước retrieval nhưng bị loại sau cross-encoder/ngưỡng điểm lọc.
- `sql_arg_error`: Gọi đúng tool SQL nhưng truyền sai tham số lọc (tên quận, ngày giờ, tên sân).
- `route_misclassification`: Phân luồng sai (ví dụ đáng lẽ `mixed`/`sql` nhưng đi `rag` hoặc `direct`).
- `context_degradation`: Mất thông tin từ các lượt trước trong chuỗi hội thoại `G2`.
- `cache_false_positive`: L1/L2 Cache trả nhầm câu trả lời (dính bẫy từ đối lập, sai audience hoặc cache nhầm SQL).
- `rbac_leak`: Rò rỉ tài liệu `private_company_knowledge/`, dữ liệu chủ sân, IDOR hoặc vượt qua lớp kiểm soát quyền.
- `llm_hallucination`: Ngữ cảnh truy xuất đầy đủ nhưng LLM tự bịa số liệu, chính sách hoặc từ chối sai.
- `ocr_accent_noise`: Lỗi dấu/chữ do nguồn OCR ảnh hướng dẫn làm lệch điểm truy xuất hoặc sai nội dung.

---

## 6. Ghi chú triển khai chạy tự động

- **Thứ tự chạy bắt buộc:** Chạy theo đúng thứ tự `E01` → `E60` vì nhóm `G6_CACHE_L1` (`E38`–`E41`) và `G7_CACHE_L2_AND_TRAPS` (`E44`–`E49`) phụ thuộc vào việc Redis đã được seed từ các câu `G1_RAG_POLICY` trước đó. Trước khi chạy toàn bộ suite, cần `FLUSHDB` Redis để đảm bảo trạng thái sạch.
- **Cô lập session:** Các câu có `session_id` bắt đầu bằng `iso_*` chạy trong phiên độc lập; các câu thuộc `G2_MULTITURN_CONTEXT` dùng chung `session_id` (`mt_chain_1`, `mt_chain_2`) theo đúng `turn_order` `1 → 4`.
- **Tích hợp framework:** Cấu trúc JSON tương thích trực tiếp để viết runner bằng `pytest` (tích hợp với `tests/` hiện có), `DeepEval` hoặc import sang `Promptfoo`.
