import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ai_model import chatbot, initialize_knowledge

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_PATH = FRONTEND_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(initialize_knowledge)
    for _ in range(3):
        print("\033[92m[FACEIT^] LIVE!\033[0m")
    yield


app = FastAPI(title="Chatbot Đặt Sân Thể Thao", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


@app.get("/")
async def serve_frontend():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống.")

    history = [{"role": m.role, "content": m.content} for m in req.messages[-10:]]

    try:
        reply = await asyncio.to_thread(chatbot, history)
        return {"reply": reply}
    except ollama.ResponseError as e:
        raise HTTPException(status_code=502, detail=f"Lỗi từ Ollama: {e.error}")
    except Exception as e:
        err_msg = str(e)
        if "Connection" in err_msg or "connect" in err_msg.lower():
            raise HTTPException(
                status_code=503,
                detail="Không kết nối được AI Local. Hãy kiểm tra Ollama đã chạy chưa.",
            )
        raise HTTPException(status_code=500, detail=f"Lỗi gọi AI: {err_msg}")
