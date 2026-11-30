import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ai_model import build_system_prompt, initialize_knowledge
from tools.tool_definitions import tools
from tools.tool_executor import execute_function

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_knowledge()
    yield


app = FastAPI(title="Chatbot Đặt Sân Thể Thao", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "frontend"), name="static")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


def run_chat_with_tools(history: List[Message]) -> str:
    messages = [
        {"role": "system", "content": build_system_prompt()},
        *[m.model_dump() for m in history[-10:]],
    ]

    for _ in range(5):
        response = ollama.chat(
            model="qwen3:4b-instruct",
            messages=messages,
            tools=tools,
            options={
                "temperature": 0.2,
                "num_ctx": 8192,
            },
        )

        assistant_message = response.message
        messages.append(assistant_message)

        if not assistant_message.tool_calls:
            return assistant_message.content or ""

        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            arguments = tool_call.function.arguments
            result = execute_function(function_name, arguments)

            messages.append(
                {
                    "role": "tool",
                    "tool_name": function_name,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

    return "Tôi chưa thể hoàn thành yêu cầu."


@app.get("/")
async def serve_frontend():
    return FileResponse(FRONTEND_PATH)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống.")

    try:
        reply = await asyncio.to_thread(run_chat_with_tools, req.messages)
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