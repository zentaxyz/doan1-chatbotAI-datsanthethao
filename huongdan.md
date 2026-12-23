# Hướng Dẫn Cài Đặt và Chạy Dự Án
## 1. Yêu cầu cài đặt trước

Trước khi bắt đầu, hãy cài đặt sẵn các phần mềm sau:

1. **Git:** [Tải Git tại đây](https://git-scm.com/downloads)
2. **Ollama** (dùng để chạy mô hình ngôn ngữ lớn cục bộ): [Tải Ollama tại đây](https://ollama.com/download)
3. **Trình quản lý gói `uv` hoặc Python 3.13+:**
   - **[uv](https://docs.astral.sh/uv/)** vì `uv` tự động tải đúng Python 3.13 và cài đặt toàn bộ thư viện chuẩn xác theo `uv.lock` chỉ bằng một lệnh.
4. **Docker Desktop & Redis 8+:** [Tải Docker Desktop tại đây](https://www.docker.com/products/docker-desktop/) 
---
## 2. Các bước cài đặt chi tiết
### Bước 1: Tải mã nguồn từ GitHub
Mở Terminal (hoặc **PowerShell** ) và chạy:

```bash
git clone https://github.com/zentaxyz/datsan-web.git
cd datsan-web
```
---

### Bước 2: Thiết lập môi trường Python & Cài đặt thư viện



####  — Dùng `uv`

1. Nếu máy chưa có `uv`, chạy lệnh cài đặt:
   - **(PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   *(Sau khi cài xong, hãy tắt và mở lại cửa sổ Terminal để nhận lệnh `uv`).*

2. Tại thư mục gốc của dự án, chạy:
   ```bash
   uv sync
   ```
   > `uv` sẽ tự động tải Python 3.13 (nếu máy chưa có), tạo môi trường ảo `.venv/` và cài đầy đủ mọi thư viện.

---

### Bước 3: Tải mô hình ngôn ngữ trên Ollama

Hãy chắc chắn rằng ứng dụng **Ollama** đang chạy nền (hoặc mở một cửa sổ Terminal chạy `ollama serve`), sau đó kéo model mặc định về máy (~2.5 GB):

```bash
ollama pull qwen3:4b-instruct
```

Kiểm tra lại danh sách model đã cài:

```bash
ollama list
```

---

### Bước 4: Cài đặt Docker, khởi chạy Redis 8 và tạo file `.env`

#### 4.1. Cài đặt Docker & chạy Redis 8

1. **Cài đặt Docker Desktop (nếu máy chưa có):**
   - Tải bộ cài đặt tại [Docker Desktop](https://www.docker.com/products/docker-desktop/), chạy file cài đặt (giữ tích chọn **Use WSL 2** trên Windows) và khởi động lại máy nếu được yêu cầu.
   - Mở ứng dụng **Docker Desktop** lên và đợi góc dưới bên trái báo **Engine running**.
   - Kiểm tra Docker đã sẵn sàng trên PowerShell:
     ```powershell
     docker --version
     ```

2. **Tạo và chạy container Redis 8 (chỉ chạy lệnh `docker run` ở lần đầu tiên):**
   ```powershell
   docker run -d --name redis8 --restart unless-stopped -p 6379:6379 -v redis8_data:/data redis:8
   ```
   - Kiểm tra Redis đã phản hồi chưa:
     ```powershell
     docker exec -it redis8 redis-cli ping
     ```
     *(Màn hình hiện `PONG` là Redis 8 đã chạy thành công).*
   - **Lưu ý cho những lần sử dụng sau:** Chỉ cần mở Docker Desktop hoặc dùng:
     ```powershell
     docker start redis8   # Bật lại Redis
     docker stop redis8    # Tạm dừng Redis khi không dùng
     ```


#### 4.2. Tạo file biến môi trường `.env`

Tạo file `.env` từ file mẫu `.env.example`:

- **(PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```

---

#### Bước 5. Đồng bộ tài liệu PDF vào ChromaDB (Bắt buộc chạy 1 lần đầu sau khi tải về)

Bạn cần chạy:

```powershell
uv run python -m functions.knowledge sync
```

*(Tùy chọn)* Chạy thử một truy vấn tìm kiếm tài liệu để kiểm tra RAG:
```powershell
uv run python -m functions.knowledge search "chính sách hoàn tiền khi hủy lịch đặt sân" --hybrid
```
---

### Bước 6: Chạy Chatbot

Khởi động giao diện trò chuyện trên Terminal:

```bash
uv run --env-file .env python ai_model.py
```

*(Hoặc chạy `python ai_model.py` nếu đang kích hoạt sẵn `.venv`).*

---
### Bước 7: Chạy giao diện Web qua FastAPI (API Server)

Sau khi hoàn tất các bước cài đặt (Ollama đang chạy, Redis và Docker đã bật, đã sync ChromaDB), bạn có thể khởi chạy server web để dùng giao diện trình duyệt .

#### 7.1. Chạy lên trên web 
- **(PowerShell / Terminal):**
  ```powershell
  uv run --env-file .env uvicorn backend.main:app --port 8000
#### 7.2.Chạy chỉ để check/sửa fronted web 
- **(Powershell / Terminal):**
  ```powershell
  \$env:SKIP_WARMUP="1"; uv run uvicorn backend.main:app --reload
#### 7.3.Để check log và debug nhanh
- **(Powershell / Terminal):**
  ````powershell
  uv run --env-file .env fastapi dev backend/main.py --port 8000
- Để check redis stats truy cập : http://127.0.0.1:8000/api/cache/stats
---

## 1. Sử dụng trong giao diện Chat & Câu hỏi mẫu

### Các lệnh điều khiển nhanh trong khung chat

| Lệnh | Chức năng |
| :--- | :--- |
| `/whoami` | Kiểm tra quyền và trạng thái đăng nhập hiện tại |
| `/login KH001` | Giả lập đăng nhập tài khoản khách hàng (ví dụ: `KH001`, `KH002`...) |
| `/staff` | Chuyển sang quyền nhân viên (`role=staff`) để tra cứu toàn hệ thống |
| `/logout` | Đăng xuất về khách vãng lai và xóa lịch sử hội thoại |
| `/cache` | Xem số liệu thống kê bộ nhớ đệm Redis |
| `clear` hoặc `reset` | Xóa lịch sử hội thoại hiện tại để bắt đầu chủ đề mới |
| `exit` | Thoát chương trình |


## 2. Các lệnh tiện ích khác

- **Cập nhật lại dữ liệu RAG khi thêm/sửa/xóa file PDF trong thư mục `knowledge/`:**
  ```powershell
  uv run python -m functions.knowledge sync
  ```
- **Ép lập chỉ mục lại toàn bộ tài liệu từ đầu:**
  ```powershell
  uv run python -m functions.knowledge sync --force
  ```
- **Chạy bộ kiểm thử tự động (Unit Tests):**
  ```powershell
  uv run pytest
  ```
- **Bắt buộc phải cài model quét ảnh(OCR):**
  ```powershell
  uv run python -c "from liteparse import models; models.pull('ocria-nano')"
  ```
---

## 3. Xử lý các lỗi thường gặp (Troubleshooting)

1. **Lỗi `Failed to connect to Ollama` / `ConnectionError`:**
   - Ứng dụng Ollama chưa chạy. Hãy mở **Ollama** từ Start Menu hoặc mở Terminal khác gõ `ollama serve`.
2. **Lỗi `model 'qwen3:4b-instruct' not found`:**
   - Chưa tải model về máy. Chạy lệnh: `ollama pull qwen3:4b-instruct`.
3. **Lỗi Docker `error during connect` hoặc `Conflict. The container name "/redis8" is already in use`:**
   - Nếu báo `error during connect`: Mở ứng dụng **Docker Desktop** lên và chờ trạng thái chuyển sang **Engine running**.
   - Nếu báo tên `/redis8` đã tồn tại: Chạy `docker start redis8` thay vì `docker run`.
4. **Hỏi về quy định/chính sách nhưng bot luôn trả lời *"Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống"*:**
   - Bạn chưa đồng bộ tài liệu vào ChromaDB sau khi clone. Hãy chạy: `uv run python -m functions.knowledge sync`.
5. **Lỗi PowerShell chặn chạy script kích hoạt `.venv` (`Activate.ps1 cannot be loaded because running scripts is disabled`):**
   - Dùng trực tiếp `uv run --env-file .env python ai_model.py` (không cần activate), hoặc mở quyền tạm thời cho phiên PowerShell hiện tại bằng lệnh:
     ```powershell
     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
     ```
