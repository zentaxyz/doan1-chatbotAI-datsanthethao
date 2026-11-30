import os
from pathlib import Path
from typing import List, Literal

import httpx
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPT_PATH = BASE_DIR / "prompts" / "system_prompt_v1.md"
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "local")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))

app = FastAPI(title="Chatbot Đặt Sân Thể Thao")
app.mount("/static", StaticFiles(directory=BASE_DIR / "frontend"), name="static")

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


def load_system_prompt() -> str:
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8").strip()
    return "Bạn là trợ lý tư vấn đặt sân thể thao."


@app.get("/")
async def serve_frontend():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống.")

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": load_system_prompt()},
            *[m.model_dump() for m in req.messages[-10:]],  # Giữ 10 lượt gần nhất
        ],
        "temperature": 0.2,  # Thấp để giảm bịa đặt
    }

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
            resp = await client.post(
                f"{LLM_BASE_URL}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
            reply = data["choices"][0]["message"]["content"]
            return {"reply": reply}
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Không kết nối được AI Local. Hãy kiểm tra Ollama/LM Studio đã chạy chưa.",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="AI Local phản hồi quá lâu (timeout).",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi gọi AI: {str(e)}")