"""
API FastAPI qui expose l'agent (RAG + outils) sur un endpoint /chat.

Lancer :
    uvicorn main:app --reload --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import build_agent_executor

app = FastAPI(title="Assistant IA - RAG + Agent", version="0.1.0")

# Autorise le frontend (fichier local ou dev server) à appeler l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_executor = None
_history: list = []


def get_executor():
    global _executor
    if _executor is None:
        _executor = build_agent_executor()
    return _executor


class ChatRequest(BaseModel):
    message: str
    reset_history: bool = False


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    global _history
    if req.reset_history:
        _history = []

    executor = get_executor()
    result = executor.invoke({"input": req.message, "chat_history": _history})
    reply = result["output"]

    _history.append(("human", req.message))
    _history.append(("ai", reply))

    return ChatResponse(reply=reply)
