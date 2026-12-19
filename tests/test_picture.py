from liteparse import LiteParse, models

# Đảm bảo model đã sẵn sàng (tự bỏ qua nếu đã tải trước đó)
models.pull("ocria-nano")

# Khởi tạo parser dùng backend OCRia-nano, xuất ra Markdown
parser = LiteParse(ocr_backend="ocria-nano", output_format="markdown")

# Đọc file PDF scan hoặc ảnh chụp (bảng giá, nội quy, phiếu thu...)
result = parser.parse(
    r"C:\Users\JackM\Documents\code\python\chatbot-rag-sql-router\knowledge\1797598895304_1972701401449680661_g3848436703150401821_89021afb2689968c88e85537f5ed7f2f.jpg"
)
print(result.text)
