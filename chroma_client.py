from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "database" / "chroma"

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_or_create_collection(name="quanlydatsan_knowledge")
