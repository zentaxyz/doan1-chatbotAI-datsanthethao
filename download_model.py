from pathlib import Path

from huggingface_hub import snapshot_download

# Đường dẫn project
BASE_DIR = Path(__file__).resolve().parent

# Thư mục lưu model
MODEL_PATH = BASE_DIR / "models" / "multilingual-e5-small"

# Model trên Hugging Face
MODEL_NAME = "intfloat/multilingual-e5-small"


def download_model():
    if MODEL_PATH.exists() and any(MODEL_PATH.iterdir()):
        print("Model da ton tai, khong can tai lai.")
        print(f"Duong dan: {MODEL_PATH}")
        return

    print("Dang tai multilingual-e5-small...")
    print("Vui long cho den khi tai xong.")

    snapshot_download(repo_id=MODEL_NAME, local_dir=str(MODEL_PATH))

    print("\nTai model thanh cong!")
    print(f"Model duoc luu tai: {MODEL_PATH}")


if __name__ == "__main__":
    download_model()
