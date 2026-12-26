### [CẤU HÌNH]
- OUTPUT_PATH: benchmark_results/testcase.md   # Đổi thành testcase.md ở thư mục gốc nếu muốn commit lên GitHub
- REPO_DOMAIN: ALObooking.com (Chatbot RAG + SQL đặt sân thể thao)
- TESTSET_PATH: benchmark_results/testset.json
- LOG_PATH: benchmark_results/log.csv
- EXTRA_LOG_PATH: benchmark_results/log_extra.csv
- META_PATH: benchmark_results/versions_meta.json

---

Hãy tổng hợp và viết một tài liệu quy trình kiểm thử hoàn chỉnh (Single Source of Truth) bằng tiếng Việt vào file `OUTPUT_PATH`. Tài liệu này dùng làm sổ tay chuẩn cho cả nhóm khi kiểm thử xuyên suốt các phiên bản Git (`v0`, `alpha`, `beta`, `v1`, `v2`, ...) và làm chuẩn đầu vào cho các lần chạy benchmark bằng Antigravity.

### Quy tắc thực hiện bắt buộc
1. **CHỈ** tạo/cập nhật duy nhất file `OUTPUT_PATH` (và đảm bảo `benchmark_results/` có mặt trong `.git/info/exclude` nếu `OUTPUT_PATH` nằm trong `benchmark_results/`).
2. **KHÔNG** sửa code nghiệp vụ lõi, prompt, RAG, SQL, frontend, `pyproject.toml`, hay `uv.lock`.
3. **KHÔNG** tự bịa số liệu chạy thử hay điểm số. Nếu trong `benchmark_results/` hiện đã có sẵn file (`testset.json`, `log.csv`, `versions_meta.json`, `grading/*.csv`, `charts/*.png`), chỉ thêm 1 mục nhỏ ghi nhận trung thực trạng thái thực tế hiện có (phiên bản nào đã chạy, đã chấm chưa); nếu chưa có thì ghi khung trống.
4. Trình bày rõ ràng bằng Markdown (bảng, checklist, khối lệnh PowerShell, khối code Python), giữ nguyên đầy đủ tất cả chi tiết kỹ thuật bên dưới, không tóm tắt rút gọn.

---

### Nội dung bắt buộc phải có đầy đủ trong `testcase.md`

#### 1. Mục tiêu đồ án, trọng số & nguyên tắc cốt lõi
- Trả lời 3 câu hỏi chính: (1) dữ liệu đủ tốt để trả lời đúng không, (2) đã tối ưu prompt/RAG ra sao để giảm token và thời gian, (3) mỗi phiên bản thay đổi bao nhiêu có số liệu chứng minh không.
- Bảng 4 tiêu chí chấm điểm:
  - Thu thập và xử lý dữ liệu: **30%**
  - Tối ưu prompt và RAG: **25%** (tối thiểu 4 lần tối ưu, giải thích được lý do)
  - Thống kê từng lần tối ưu: **20%** (bảng log đủ cột, so sánh được với bản gốc `beta`)
  - Kiểm thử 30 câu hỏi: **25%** (đáp án chuẩn viết trước, thang điểm 0–2, phân tích câu sai)
- Nguyên tắc: *"Không có số liệu thì không tính là tối ưu"*.
- Công thức chi phí token & phân tách thời gian:
  - `T_tổng = T_system_prompt + T_lịch_sử_chat + k * T_chunk + T_câu_hỏi + T_trả_lời`
  - `Thời gian phản hồi = t_retrieval + t_prefill (đọc đầu vào) + t_gen (sinh câu trả lời)`
- Luật vàng & quy tắc chọn phiên bản tốt nhất:
  - Chạy đủ 30 câu baseline sau mỗi thay đổi.
  - Tiết kiệm token mà độ chính xác giảm quá **5 điểm phần trăm** so với bản tốt nhất thì không chấp nhận (trừ khi giải thích được sự đánh đổi).
  - Phiên bản tốt nhất = bản rẻ và nhanh nhất trong nhóm có `Độ chính xác (%) >= (Độ chính xác cao nhất - 5 điểm)`.

#### 2. Kiến trúc kiểm thử & quy tắc cách ly Git đa phiên bản
- Do các phiên bản (`v0`, `alpha`, `beta`, `v1`...) nằm ở các nhánh/tag/commit khác nhau và có code khác nhau (ví dụ bản cũ chỉ chạy qua terminal, bản mới có FastAPI), quy trình test dùng **`git checkout <nhánh/tag/commit>`**, không tạo profile giả lập vòng lặp tối ưu.
- Thông số cố định cho mọi phiên bản:
  - Model: `qwen3:4b-instruct` (Local Ollama), **`temperature = 0`**
  - Vai trò mặc định: `KhachHang`
  - Môi trường: `uv` (Python 3.13, Windows PowerShell)
  - `CACHE_MODE`: `off` (flush/tắt Redis cache trước mỗi lượt chạy ở `v0–v5` để tránh L1 Cache làm sai lệch thời gian TB qua 3 lần đo); `on` chỉ dùng khi đo riêng hiệu quả Redis Cache.
  - `MODE`: `auto` | `api` (gọi FastAPI khi server chạy) | `python` (import gọi thẳng hàm chat trong `ai_model.py` cho các bản terminal).
- Cấu trúc thư mục cô lập `benchmark_results/` (thêm `benchmark_results/` vào `.git/info/exclude` để không mất dữ liệu hay conflict khi đổi nhánh):
  - `testset.json` (bộ đề đóng băng)
  - `versions_meta.json` (lưu `version`, `changes_note`, `git_branch`, `git_commit`, `git_tag`, `cache_mode`, `mode`, `model`, `tested_at`)
  - `log.csv` (file chung tích lũy 9 cột chuẩn đồ án)
  - `log_extra.csv` (số liệu phụ: breakdown token, `t_prefill`, `t_gen`, `route`, `security_leak`, `error_cause`, `git_commit`, `cache_mode`, `token_source`)
  - `data_report_<VERSION>.md` & `data_export/{raw,clean}/`
  - `raw_runs/<VERSION>_runs.jsonl` (đủ 3 lượt chạy thô)
  - `grading/{RUBRIC_GUIDE.md, <VERSION>_grader1.csv, <VERSION>_grader2.csv, <VERSION>_final.csv}`
  - `charts/{01_tokens_stacked.png, 02_latency_bar.png, 03_accuracy_context_line.png, 04_heatmap_30q.png, 05_tradeoff_scatter.png}`
  - `summary_report.md`, `detail_<DETAIL_VERSION>.md`, `_runner/`
- Không sửa `pyproject.toml` / `uv.lock`; khi vẽ biểu đồ dùng `uv run --with pandas --with matplotlib python ...`.

#### 3. Bước 0 — Bộ 30 câu hỏi baseline đóng băng (`testset.json`)
- Đọc trực tiếp file `TESTSET_PATH` (đảm bảo đã có câu 16 bản Hybrid SQL + RAG nếu bạn đã cập nhật; tuyệt đối **KHÔNG** chỉnh sửa nội dung file JSON và **KHÔNG** tự bịa thêm câu).
- Chuyển nguyên văn toàn bộ 30 câu trong file JSON thành bảng Markdown trong `testcase.md`, gồm đủ các cột:
  `# | Mức | Phiên (isolated/continuous) | Nhóm (category) | Câu hỏi (query) | Đáp án chuẩn (expected_answer) | source_ids | must_contain / must_not_contain`
- Ghi rõ bên dưới bảng 3 quy ước:
  - Câu 1–20 (`isolated`): mỗi câu 1 phiên mới. Câu 21–30 (`continuous`): giữ chung 1 phiên `conv_21_30`, chạy đúng thứ tự `turn_order` từ 1 đến 10, không reset giữa chừng.
  - `source_ids` chỉ dùng làm mã đối chiếu khi chấm tay, **không** so khớp chuỗi cứng với tên file PDF chatbot in ra.
- Giải thích rõ:
  - `source_ids` là mã quy chiếu gọn để đối chiếu đáp án chuẩn và chấm nguồn, **không** so khớp chuỗi cứng với tên file PDF mà chatbot in ra.
  - Các bài test phụ (RBAC mở rộng, bẫy cache L2) tách riêng khỏi 30 câu baseline.

#### 4. Bước 1 — Kiểm kê dữ liệu & chuẩn hóa metadata (`audit_data`)
- Chỉ chạy khi bắt đầu (`AUDIT_DATA: true`) hoặc khi phiên bản Git mới có thay đổi dữ liệu/chunking.
- Chuẩn lưu trữ `data_export/raw/` và `data_export/clean/` với đủ 6 trường metadata: `id`, `title`, `source_url`, `topic`, `year`, `updated_at`.
- Bảng thống kê dữ liệu bắt buộc trong `data_report_<VERSION>.md`: tổng số tài liệu nguồn (PDF + bảng/view SQLite), tổng số chunk ChromaDB & độ dài TB, tổng số token bộ dữ liệu RAG, số tài liệu/chunk theo `topic`, và tỷ lệ bao phủ 30 câu (mục tiêu 100% câu trong phạm vi).

#### 5. Bước 2 — Chạy 30 câu baseline & ghi log (`log.csv` + `log_extra.csv`)
- Quy tắc chạy: đúng thứ tự `q_id = 1..30`, Q1–20 `isolated`, Q21–30 `continuous`, `RUNS = 3` lượt lấy trung bình, dùng `time.perf_counter()`, `temperature = 0`, flush Redis khi `CACHE_MODE = off`.
- Chế độ **upsert an toàn**: khi chạy lại cùng `VERSION`, chỉ thay thế 30 dòng của `VERSION` đó trong `log.csv`, giữ nguyên các phiên bản khác.
- Chèn nguyên văn khung code Python `log_row()`:
  ```python
  import time, csv


  def log_row(
      version,
      q_id,
      usage,
      t_retrieval,
      t_total,
      answer,
      score="",
      ctx="",
      file="benchmark_results/log.csv",
  ):
      with open(file, "a", newline="", encoding="utf-8") as f:
          csv.writer(f).writerow(
              [
                  version,
                  q_id,
                  usage["input_tokens"],
                  usage["output_tokens"],
                  round(t_retrieval, 3),
                  round(t_total, 3),
                  answer,
                  score,
                  ctx,
              ]
          )
  ```
- Mô tả 9 cột chuẩn của `log.csv`: `version,q_id,tin,tout,t_ret,t_total,answer,score,ctx` (nguồn token ưu tiên `prompt_eval_count`/`eval_count` của Ollama hoặc telemetry JSONL; nếu bản cũ không trả thì ghi rõ ước lượng ở `token_source` trong `log_extra.csv`).
- Mô tả các cột của `log_extra.csv`: breakdown token (`T_system_prompt`, `T_history`, `T_context_chunks`, `T_question`, `T_answer`), breakdown thời gian (`t_ret`, `t_prefill`, `t_gen`, `t_total`), `route`, `security_leak` (quét `must_not_contain` cho Q9, Q10, Q19 → `OK`/`LEAK`), `error_cause`, `git_commit`, `cache_mode`, `token_source`.
- Lưu log thô 3 lượt vào `raw_runs/<VERSION>_runs.jsonl`.

#### 6. Bước 3 — Chấm điểm 2 người độc lập & xử lý CSV trên Excel
- Hai action: `draft` (tạo `<VERSION>_grader1.csv`, `<VERSION>_grader2.csv` và `RUBRIC_GUIDE.md`) và `reconcile` (kiểm tra hợp lệ, liệt kê câu `CONFLICT` giữa 2 người, chốt `<VERSION>_final.csv`, nạp `score`/`ctx` vào `log.csv` và `error_cause` vào `log_extra.csv`).
- 12 cột phiếu chấm (mã hóa `utf-8-sig`): `q_id,level,category,query,expected_answer,source_ids,answer,auto_check_hint,score,ctx,error_cause,note`.
- Bảng Rubric 0–2 đầy đủ cho `score` (câu 1–30, nêu rõ tiêu chí riêng cho bảo mật SQL Q9/10/19) và `ctx` (chỉ câu 21–30).
- 5 nhãn `error_cause` duy nhất (khi `score < 2`): `thiếu dữ liệu`, `RAG lấy sai`, `mô hình hiểu sai`, `mất ngữ cảnh`,`ghi_sai_nguồn`.
- Bảng quy ước trừ điểm **thiếu nguồn**:
  - RAG & Hybrid (`1–5, 12–14, 16, 18, 27`): Có trừ xuống 1 điểm nếu không trích tài liệu/điều khoản; ghi `error_cause = mô hình hiểu sai`, `note = thiếu nguồn`.
  - SQL thuần (`6–8, 11, 15, 17, 21–24, 26`): Thống nhất 1 quy ước cố định cho toàn bộ `beta→ vN` (hoặc 2 điểm nếu chỉ bắt buộc nguồn PDF, hoặc 1 điểm nếu bắt buộc nguồn hệ thống).
  - Bảo mật SQL, từ chối, tính toán & tóm tắt (`9, 10, 19, 20, 25, 28–30`): Không trừ điểm thiếu nguồn PDF.

#### 7. Bước 4 — Tổng hợp báo cáo & vẽ đủ 4+1 biểu đồ (`pandas` + `matplotlib`)
- Chèn nguyên văn đoạn code Python kiểm tra & tổng hợp đã vá 3 lỗi Excel/CSV:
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
      names=[
          "version",
          "q_id",
          "tin",
          "tout",
          "t_ret",
          "t_total",
          "answer",
          "score",
          "ctx",
      ],
  )

  for col in ["q_id", "tin", "tout", "t_ret", "t_total", "score", "ctx"]:
      log[col] = pd.to_numeric(log[col], errors="coerce")

  assert log.groupby("version")["q_id"].nunique().eq(30).all(), (
      "Mỗi phiên bản phải đủ 30 câu"
  )
  assert len(log) == log["version"].nunique() * 30, (
      "Có dòng bị trùng q_id trong một phiên bản"
  )
  assert log["score"].notna().all(), "Còn câu chưa chấm score (0-2)"
  assert log.loc[log["q_id"] >= 21, "ctx"].notna().all(), (
      "Còn câu 21-30 chưa chấm ctx (0-2)"
  )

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
- Lệnh chạy không đụng `pyproject.toml`: `uv run --with pandas --with matplotlib python <script>`.
- Quy tắc vẽ & danh sách 5 biểu đồ (300 DPI, font hỗ trợ tiếng Việt trên Windows, tiêu đề nêu kết luận kèm con số, phụ đề `"Trên 30 câu baseline"` + đơn vị, tô màu xanh dương nổi bật cho bản được chọn / xám cho các bản khác, giữ nguyên bản tụt điểm kèm chú thích):
  1. `01_tokens_stacked.png`: Cột chồng `Token vào TB + Token ra TB`, ghi tổng trên đỉnh cột.
  2. `02_latency_bar.png`: Cột `Thời gian phản hồi TB (s)` (tách `t_ret` nếu > 0), ghi số giây trên đỉnh.
  3. `03_accuracy_context_line.png`: Đường `Độ chính xác (%)` & `Điểm ngữ cảnh (%)` kèm nét đứt `Ngưỡng: bản tốt nhất - 5 điểm`.
  4. `04_heatmap_30q.png`: Heatmap `phiên bản × 30 câu` (`cmap="RdYlGn"`, `vmin=0, vmax=2`), chia 3 khối `Dễ (1–10) | Trung bình (11–20) | Khó, hội thoại (21–30)` + cột `% chính xác` bên phải.
  5. `05_tradeoff_scatter.png` (khuyến khích): Phân tán `Token tổng TB (X)` vs `Độ chính xác % (Y)`, vùng tối ưu góc trên bên trái.
- Công thức & khung bảng Markdown:
  - `% thay đổi = (v_n - v_0) / v_0 * 100` (riêng `acc` ghi chênh lệch điểm phần trăm; `Chi phí / 30 câu` ghi `0 VNĐ (Local Ollama)`).
  - **Bảng tổng hợp 9 cột** (`summary_report.md`): `Phiên bản | Thay đổi | Token vào TB | Token ra TB | Thời gian TB (s) | Chi phí / 30 câu | Độ chính xác (%) | Điểm ngữ cảnh (%) | So với v0`.
  - **Bảng phụ theo mức độ & bảo mật SQL**: `Phiên bản | Dễ (1–10) | Trung bình (11–20) | Khó (21–30) | Bảo mật SQL (9,10,19) | Trạng thái Leak | Git commit`.
  - **Bảng chi tiết 30 câu 10 cột** (`detail_<DETAIL_VERSION>.md`): `# | Mức | Đáp án chuẩn (id nguồn) | Câu trả lời của chatbot | Điểm đúng (0-2) | Điểm ngữ cảnh (0-2) | Token vào | Token ra | Thời gian (s) | Nguyên nhân nếu sai`.

#### 8. Trạng thái tiến độ hiện tại (tự kiểm tra thực tế)
- Kiểm tra thư mục `benchmark_results/` hiện tại và liệt kê ngắn gọn file nào đã có, phiên bản nào đã ghi vào `log.csv`, đã có điểm `score`/`ctx` hay chưa.

---

### Kết thúc lượt chạy:
- Báo lại đường dẫn file `OUTPUT_PATH`, xác nhận `benchmark_results/` đã nằm trong `.git/info/exclude`, và tóm tắt nhanh trạng thái các file benchmark đang có trong workspace.