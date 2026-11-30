# datsan-web
bài tập lớn cuối kì java-web đặt sân 
# AloBooking AI – RAG Chatbot

Chatbot AI hỗ trợ hỏi đáp thông tin về nền tảng đặt sân thể thao AloBooking. Dự án sử dụng mô hình ngôn ngữ chạy local kết hợp với Retrieval-Augmented Generation (RAG), ChromaDB và dữ liệu từ hệ thống quản lý đặt sân.

## Cài đặt môi trường Python
Cài uv:

pip install uv

Tạo môi trường và cài đặt các thư viện:

uv sync
Kích hoạt môi trường ảo trên Windows PowerShell:

powershell
.venv\Scripts\activate

## Cài đặt mô hình AI bằng Ollama
Cài đặt Ollama từ:

https://ollama.com/

Tải mô hình Qwen3:

ollama pull qwen3:4b-instruct

Kiểm tra mô hình:

ollama list

Chạy thử:

ollama run qwen3:4b-instruct
## Cài đặt Embedding Model
Dự án sử dụng:
intfloat/multilingual-e5-small
cách cài:

uv add huggingface-hub

rồi chạy:

uv run python download_model.py

Nếu model chưa có trên máy, cần tải model trước khi chạy chatbot!!!

## Dữ liệu RAG
Thư mục `knowledge/` chứa các tài liệu PDF được sử dụng làm nguồn kiến thức cho chatbot.
## Chạy chatbot
uv run python ai_model.py

**AloBooking AI – Local Vietnamese RAG Chatbot**