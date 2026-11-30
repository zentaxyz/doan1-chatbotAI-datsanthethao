from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "database" / "quanlydatsan.db"


def connect_sqlite():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn
