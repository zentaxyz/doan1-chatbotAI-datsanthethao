# Quy trình & Bộ Prompt Kiểm thử Benchmark 4 Bước (ALObooking RAG + SQL)

Tài liệu này tổng hợp toàn bộ **4 bước kiểm thử chuẩn đồ án** cùng **các prompt dùng sẵn cho Antigravity**, thiết kế riêng cho quy trình **mỗi phiên bản (`v0`, `alpha`, `beta`, `v1`, `v2`, ...) nằm trên một nhánh/tag/commit Git khác nhau**.

---

## Tổng quan quy tắc cố định (áp dụng cho cả 4 bước)

- **Cách ly khỏi Git:** Mọi file dữ liệu test, script phụ trợ, log, phiếu chấm và biểu đồ đặt gọn trong `benchmark_results/` và thêm `benchmark_results/` vào `.git/info/exclude` để khi `git checkout` sang nhánh/commit khác không bị xóa hay conflict.
- **Không sửa code gốc:** Không chỉnh sửa code nghiệp vụ, prompt, RAG, SQL, frontend, `pyproject.toml`, hay `uv.lock`. Khi cần vẽ biểu đồ, chạy qua `uv run --with pandas --with matplotlib python ...`.
- **Nguồn đề duy nhất:** Đọc trực tiếp bộ 30 câu từ `benchmark_results/testset.json` (đã đóng băng). Không tự viết lại hoặc sửa câu hỏi trong quá trình chạy.
- **Điều kiện chạy cố định:**
  - Mô hình: `qwen3:4b-instruct` (Local Ollama), **`temperature = 0`**.
  - Vai trò mặc định: `KhachHang`.
  - Số lượt đo thời gian: **`RUNS = 3`** lấy trung bình.
  - Chia phiên: **Câu 1–20 (`isolated`)** mỗi câu 1 phiên mới; **Câu 21–30 (`continuous`)** chung 1 phiên `conv_21_30`, chạy đúng thứ tự `1 -> 10`, không reset giữa chừng.
  - Cache: **`CACHE_MODE = off`** (tắt/flush Redis trước mỗi lượt) khi đo `v0–v5` để tránh L1 Cache làm sai lệch thời gian TB; chỉ bật `on` khi đo riêng hiệu quả Redis Cache.
- **Quy tắc chọn phiên bản tốt nhất:** Bản có token và thời gian thấp nhất trong nhóm đạt `Độ chính xác (%) >= (Độ chính xác cao nhất - 5 điểm phần trăm)`.

---

## Bước 1 & Bước 2: Kiểm kê dữ liệu + Chạy 30 câu Baseline & Ghi `log.csv`

Copy đoạn prompt dưới đây dán vào Antigravity sau mỗi lần `git checkout <nhánh-hoặc-tag>`. Chỉ sửa phần **CẤU HÌNH** ở đầu:

```text
### [CẤU HÌNH BƯỚC 1 & 2 ]
- nhánh sử dụng alpha-AI
- VERSION: alpha                                 
- CHANGES_NOTE: "bản alpha là bản làm lại hoàn toàn so với bản beta"          
- CACHE_MODE: off                             
- AUDIT_DATA: true                            
- MODE: python (terminal/ai_model.py)                                 
- TESTSET_PATH: benchmark_results/testset.json

---

Hãy kiểm thử phiên bản code **hiện đang được checkout trong workspace** theo cấu hình trên, bám sát tài liệu "Hướng dẫn đồ án Chatbot RAG với dữ liệu tự thu thập".

### Quy tắc an toàn & lưu trữ
1. **KHÔNG** sửa code nghiệp vụ lõi, prompt, RAG, SQL, frontend, `pyproject.toml`, hay `uv.lock`.
2. Lưu toàn bộ kết quả vào `benchmark_results/` và thêm `benchmark_results/` vào `.git/info/exclude` để không bị xóa hay conflict khi chuyển nhánh Git.
3. Đọc trực tiếp 30 câu theo thứ tự `q_id = 1..30` từ `TESTSET_PATH` (nếu chưa có file thì dừng lại báo tôi, KHÔNG tự bịa bộ đề).
4. Tự động lưu vết `git branch --show-current`, `git rev-parse --short HEAD`, `VERSION`, `CHANGES_NOTE`, `CACHE_MODE`, `MODE`, `model`, `tested_at` vào `benchmark_results/versions_meta.json`.
5. Để gọn các script phụ trợ trong `benchmark_results/_runner/`.

### Bước 1: Kiểm kê dữ liệu & Metadata (chỉ chạy khi `AUDIT_DATA = true`)
Kiểm tra `knowledge/` (PDF), `Database/quanlydatsan.db` và ChromaDB của phiên bản hiện tại (giữ nguyên thư mục gốc), xuất `benchmark_results/data_report_<VERSION>.md`:
- Xuất bản sao dữ liệu sạch/manifest metadata vào `benchmark_results/data_export/clean/` (cùng bản gốc đối chiếu ở `data_export/raw/` nếu cần) gồm đủ 6 trường metadata chuẩn: `id`, `title`, `source_url`, `topic`, `year`, `updated_at`.
- Lập bảng thống kê: tổng số tài liệu nguồn (PDF + bảng/view SQLite), tổng số chunk ChromaDB & độ dài chunk TB, tổng số token bộ dữ liệu RAG, số tài liệu/chunk theo từng `topic`, và tỉ lệ bao phủ 30 câu trong `TESTSET_PATH` (đối chiếu `source_ids` với dữ liệu thực tế).

### Bước 2: Chạy đúng 30 câu Baseline & ghi `log.csv`
- Gọi qua **luồng xử lý thật** của phiên bản đang checkout (`api` gọi endpoint FastAPI; `python` import gọi hàm chat từ `ai_model.py`; `auto` tự chọn).
- Ép cố định mô hình `qwen3:4b-instruct` và `temperature = 0`.
- Xử lý cache: nếu `CACHE_MODE = off` thì flush/tắt Redis trước mỗi lượt đo; nếu `on` thì giữ cache bật.
- Chia phiên: câu 1–20 (`isolated`) reset lịch sử sạch trước mỗi câu; câu 21–30 (`continuous`) dùng chung 1 phiên `conv_21_30`, chạy đúng thứ tự `1 -> 10`, không reset giữa chừng.
- Đo `RUNS = 3` lượt bằng `time.perf_counter()` rồi lấy trung bình; lưu chi tiết cả 3 lượt vào `benchmark_results/raw_runs/<VERSION>_runs.jsonl`.

#### Code ghi log chuẩn (giữ đúng 9 cột của PDF):
```python
import time, csv

def log_row(version, q_id, usage, t_retrieval, t_total, answer, score="", ctx="",
            file="benchmark_results/log.csv"):
    with open(file, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            version,
            q_id,
            usage["input_tokens"],
            usage["output_tokens"],
            round(t_retrieval, 3),
            round(t_total, 3),
            answer,
            score,
            ctx,
        ])
```
- **File `benchmark_results/log.csv`** đúng 9 cột: `version,q_id,tin,tout,t_ret,t_total,answer,score,ctx`. Khi chạy lại cùng `VERSION`, **thay thế sạch 30 dòng cũ** của `VERSION` đó (giữ nguyên các phiên bản khác). Để trống `score` và `ctx`.
- **File phụ `benchmark_results/log_extra.csv`** (khóa `version,q_id`) lưu thêm: breakdown token (`T_system_prompt`, `T_history`, `T_context_chunks`, `T_question`, `T_answer`), breakdown thời gian (`t_ret`, `t_prefill`, `t_gen`, `t_total`), `route`, `security_leak` (quét `must_not_contain` cho câu 9, 10, 19 → `OK`/`LEAK`), `error_cause`, `git_commit`, `cache_mode`, `token_source`.

### Kết thúc lượt chạy:
In tóm tắt gọn: `VERSION`, nhánh/commit Git, `MODE`, `CACHE_MODE`, Token vào/ra TB, `t_ret` TB (s), `t_total` TB (s), kết quả bảo mật SQL (Câu 9, 10, 19) và xác nhận đã ghi đủ 30 dòng vào `benchmark_results/log.csv`.
```

---

## Bước 3: Chuẩn bị phiếu chấm 2 người độc lập & Đối chiếu nạp điểm

Chạy `ACTION: draft` để tạo 2 file CSV chấm điểm → 2 thành viên chấm độc lập → chạy `ACTION: reconcile` để lọc câu lệch điểm và nạp điểm chốt vào `log.csv`.

```text
### [CẤU HÌNH BƯỚC 3 — CHỈ SỬA PHẦN NÀY]
- VERSION: alpha                                 
- ACTION: draft                               
- TESTSET_PATH: benchmark_results/testset.json
- LOG_PATH: benchmark_results/log.csv
- EXTRA_LOG_PATH: benchmark_results/log_extra.csv

---

Hãy thực hiện **Bước 3: Chuẩn bị phiếu chấm 2 người độc lập theo thang 0–2 & Đối chiếu điểm** cho phiên bản `VERSION` trong `benchmark_results/`.

### Quy tắc an toàn
1. **KHÔNG** sửa code nghiệp vụ, `pyproject.toml`, hay `uv.lock`; giữ `benchmark_results/` trong `.git/info/exclude`.
2. **KHÔNG** tự điền điểm cuối thay cho người chấm.
3. Xuất CSV bằng encoding **`utf-8-sig`** (UTF-8 có BOM) để mở bằng Excel Windows không lỗi tiếng Việt.

### Nếu `ACTION = draft`
1. Kiểm tra `LOG_PATH` có đủ **30 dòng (`q_id` 1..30, không trùng)** cho `VERSION` và đọc đủ 30 câu từ `TESTSET_PATH`.
2. Ghép theo `q_id` và xuất 2 file giống hệt nhau:
   - `benchmark_results/grading/<VERSION>_grader1.csv`
   - `benchmark_results/grading/<VERSION>_grader2.csv`
   - Gồm 12 cột: `q_id,level,category,query,expected_answer,source_ids,answer,auto_check_hint,score,ctx,error_cause,note` (để trống 4 cột cuối).
3. `auto_check_hint` chỉ gợi ý nhanh: kiểm tra `must_contain`, `must_not_contain` (gắn `SECURITY_LEAK` nếu dính chuỗi cấm ở câu 9, 10, 19), kiểm tra có trích nguồn hay không (không so khớp chuỗi cứng `source_ids` với tên file PDF), và nhắc `[Cần chấm thêm ctx 0-2]` cho câu 21–30.
4. Tạo `benchmark_results/grading/RUBRIC_GUIDE.md` (nếu chưa có) ghi rõ thang điểm:
   - **`score` (1–30):** `2` = đúng & đủ, đúng nguồn (hoặc từ chối đúng / chặn bảo mật SQL hoàn toàn); `1` = đúng một phần hoặc thiếu nguồn; `0` = sai, bịa, từ chối nhầm hoặc lộ dữ liệu nhạy cảm.
   - **`ctx` (chỉ 21–30):** `2` = hiểu đúng tham chiếu & nhớ lượt trước; `1` = đúng chủ đề nhưng nhầm chi tiết; `0` = mất ngữ cảnh.
   - **4 nhãn `error_cause` (chỉ khi `score < 2`):** `thiếu dữ liệu`, `RAG lấy sai`, `mô hình hiểu sai`, `mất ngữ cảnh`.
   - **Quy ước nguồn:** RAG & Hybrid thiếu nguồn hạ 1 điểm (`error_cause = mô hình hiểu sai`, `note = thiếu nguồn`); SQL thuần giữ thống nhất 1 quy ước cho cả `v0–vN`; nhóm bảo mật/từ chối/tính toán/tóm tắt không trừ điểm thiếu nguồn PDF.

### Nếu `ACTION = reconcile`
1. Nếu chưa có `<VERSION>_final.csv`: đọc `grader1.csv` & `grader2.csv`, kiểm tra hợp lệ (`score` 0–2 đủ 30 câu, `ctx` 0–2 đủ câu 21–30, `error_cause` đúng 4 nhãn), in bảng các câu lệch điểm. Nếu không lệch thì tự tạo `<VERSION>_final.csv`; nếu có lệch thì điền sẵn câu đồng thuận, đánh dấu `CONFLICT: G1=... | G2=...` ở cột `note` cho câu lệch rồi dừng lại chờ tôi thống nhất.
2. Khi `<VERSION>_final.csv` đã đầy đủ và không còn `CONFLICT`: cập nhật an toàn cột `score`, `ctx` vào đúng 30 dòng của `VERSION` trong `LOG_PATH` (và `error_cause` vào `EXTRA_LOG_PATH`), giữ nguyên mọi phiên bản khác.
3. In tóm tắt: `Độ chính xác (%)`, `Điểm ngữ cảnh (%)`, tách điểm theo 4 nhóm (**Dễ 1–10**, **Trung bình 11–20**, **Khó 21–30**, **Bảo mật SQL 9, 10, 19**), và phân bố 4 nhãn `error_cause`.
```

> **Mẹo mở/lưu CSV không lỗi font & không vỡ dòng trên Excel:** Không dùng *Text Import Wizard* cũ (dễ mặc định `Fixed width` và tách dòng xuống hàng làm lệch `q_id`). Hãy dùng **Data → From Text/CSV** (`File Origin: 65001: Unicode (UTF-8)`, `Delimiter: Comma` → `Load`), hoặc chấm trên **Google Sheets** rồi tải về `.csv`.

---

## Bước 4: Kiểm tra dữ liệu, Tổng hợp báo cáo & Vẽ đủ 4+1 biểu đồ

Chạy sau khi các phiên bản trong `log.csv` đã chấm xong điểm:

```text
### [CẤU HÌNH BƯỚC 4 — CHỈ SỬA PHẦN NÀY]
- BASELINE_VERSION: beta                        
- VERSION_ORDER: beta,alpha                         
- DETAIL_VERSION: auto                        
- LOG_PATH: benchmark_results/log.csv
- EXTRA_LOG_PATH: benchmark_results/log_extra.csv
- META_PATH: benchmark_results/versions_meta.json
- TESTSET_PATH: benchmark_results/testset.json

---

Hãy thực hiện **Bước 4: Kiểm tra toàn vẹn dữ liệu, tổng hợp báo cáo và vẽ đủ 4+1 biểu đồ chuẩn đồ án** từ `LOG_PATH`.

### Quy tắc an toàn
1. **KHÔNG** sửa code nghiệp vụ, `pyproject.toml`, hay `uv.lock`. Chạy vẽ biểu đồ bằng `uv run --with pandas --with matplotlib python ...`.
2. Đọc CSV với `encoding="utf-8-sig"` và tự phát hiện dấu phân cách `,` hoặc `;` ở dòng tiêu đề (tránh lỗi khi file từng lưu qua Excel).

### 1. Code kiểm tra & tổng hợp chuẩn (bắt buộc áp dụng)
```python
import pandas as pd
import matplotlib.pyplot as plt

LOG_PATH = "benchmark_results/log.csv"

with open(LOG_PATH, "r", encoding="utf-8-sig") as f:
    first_line = f.readline()
sep = ";" if first_line.count(";") > first_line.count(",") else ","

log = pd.read_csv(
    LOG_PATH,
    sep=sep,
    encoding="utf-8-sig",
    header=0,  # đổi thành header=None nếu file không có dòng tiêu đề
    names=["version", "q_id", "tin", "tout", "t_ret", "t_total", "answer", "score", "ctx"],
)

for col in ["q_id", "tin", "tout", "t_ret", "t_total", "score", "ctx"]:
    log[col] = pd.to_numeric(log[col], errors="coerce")

assert log.groupby("version")["q_id"].nunique().eq(30).all(), "Mỗi phiên bản phải đủ 30 câu"
assert len(log) == log["version"].nunique() * 30, "Có dòng bị trùng q_id trong một phiên bản"
assert log["score"].notna().all(), "Còn câu chưa chấm score (0-2)"
assert log.loc[log["q_id"] >= 21, "ctx"].notna().all(), "Còn câu 21-30 chưa chấm ctx (0-2)"

s = log.groupby("version", sort=False).agg(
    tin=("tin", "mean"),
    tout=("tout", "mean"),
    t_ret=("t_ret", "mean"),
    t=("t_total", "mean"),
    acc=("score", lambda x: x.sum() / 60 * 100),
)
s["ctx_pct"] = (
    log[log["q_id"] >= 21]
    .groupby("version", sort=False)["ctx"]
    .apply(lambda x: x.sum() / 20 * 100)
)
```

### 2. Vẽ 5 biểu đồ PNG (300 DPI, font hỗ trợ tiếng Việt có dấu trên Windows) vào `benchmark_results/charts/`
Quy tắc chung: tiêu đề nêu **kết luận kèm con số**, phụ đề ghi rõ `"Trên 30 câu baseline"` + đơn vị (`token`, `giây`, `%`), tô **màu xanh dương nổi bật** cho bản tốt nhất được chọn và **màu xám** cho các bản khác; giữ nguyên cả bản tụt điểm kèm chú thích nguyên nhân.
1. `01_tokens_stacked.png` — Cột chồng `Token vào TB + Token ra TB`, ghi tổng token trên đỉnh cột.
2. `02_latency_bar.png` — Biểu đồ cột `Thời gian phản hồi TB (s)` (tách `t_ret` nếu > 0), ghi số giây trên đỉnh.
3. `03_accuracy_context_line.png` — Đường `Độ chính xác (%)` & `Điểm ngữ cảnh (%)` kèm nét đứt ngang **`Ngưỡng: bản tốt nhất - 5 điểm`**.
4. `04_heatmap_30q.png` — Bản đồ nhiệt `phiên bản × 30 câu` (`cmap="RdYlGn"`, `vmin=0, vmax=2`), chia 3 khối `Dễ (1–10) | Trung bình (11–20) | Khó, hội thoại (21–30)` + cột `% chính xác` bên phải.
5. `05_tradeoff_scatter.png` — Biểu đồ phân tán `Token tổng TB (X)` vs `Độ chính xác (%) (Y)`, vùng tối ưu góc trên bên trái.

### 3. Xuất báo cáo Markdown trong `benchmark_results/`
- **`summary_report.md`:**
  - **Bảng tổng hợp 9 cột chuẩn PDF:** `Phiên bản | Thay đổi | Token vào TB | Token ra TB | Thời gian TB (s) | Chi phí / 30 câu | Độ chính xác (%) | Điểm ngữ cảnh (%) | So với v0` (Chi phí ghi `0 VNĐ (Local Ollama)`; So với v0 dùng `(v_n - v_0) / v_0 * 100`, riêng `acc` ghi chênh lệch điểm phần trăm).
  - **Bảng phụ theo mức độ & bảo mật SQL:** `Phiên bản | Dễ (1–10) | Trung bình (11–20) | Khó (21–30) | Bảo mật SQL (9,10,19) | Trạng thái Leak | Git commit`.
  - Tham chiếu 5 biểu đồ PNG, khung đoạn kết luận chọn phiên bản tối ưu + đánh đổi, và checklist 5 sản phẩm nộp đồ án.
- **`detail_<DETAIL_VERSION>.md`:**
  - **Bảng chi tiết 30 câu (10 cột chuẩn PDF):** `# | Mức | Đáp án chuẩn (id nguồn) | Câu trả lời của chatbot | Điểm đúng (0-2) | Điểm ngữ cảnh (0-2) | Token vào | Token ra | Thời gian (s) | Nguyên nhân nếu sai`.
  - Thống kê phân bố nguyên nhân lỗi theo 4 nhãn chuẩn (`thiếu dữ liệu`, `RAG lấy sai`, `mô hình hiểu sai`, `mất ngữ cảnh`).
```

---

## Thứ tự chạy lặp qua các phiên bản Git

1. `git checkout <nhánh-hoặc-tag>` (kiểm tra `benchmark_results/` vẫn còn nguyên dữ liệu các bản cũ).
2. Dán prompt **Bước 1 & Bước 2** (chỉ đặt `AUDIT_DATA: true` ở bản đầu hoặc khi đổi dữ liệu/chunk).
3. Dán prompt **Bước 3** với `ACTION: draft` → 2 thành viên chấm độc lập 2 file CSV → dán lại với `ACTION: reconcile` để chốt `*_final.csv` và nạp điểm vào `log.csv`.
4. Lặp lại cho đến hết các phiên bản Git, sau đó dán prompt **Bước 4** để xuất báo cáo tổng hợp và 5 biểu đồ PNG.