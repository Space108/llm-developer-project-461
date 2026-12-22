"""FastAPI-приложение голосового ассистента: голосовые ходы, журнал, сообщения."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from voice.assistant import Assistant


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    assistant = await asyncio.to_thread(Assistant)
    await assistant.start()
    app.state.assistant = assistant
    yield


app = FastAPI(title="Голосовой ассистент стоматологии", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/turns")
async def create_turn(
    session_id: Annotated[str, Form()],
    audio: Annotated[UploadFile, File()],
) -> dict:
    wav = await audio.read()
    body, _log = await app.state.assistant.turn(session_id, wav)
    return body


@app.get("/turns/{turn_id}")
async def get_turn(turn_id: str) -> dict:
    log = app.state.assistant.get_turn(turn_id)
    if log is None:
        raise HTTPException(status_code=404, detail="Ход не найден")
    return log


@app.get("/sessions/{session_id}/messages")
async def get_messages(session_id: str) -> list[dict]:
    return app.state.assistant.get_messages(session_id)


@app.get("/audio/{name}")
async def get_audio(name: str) -> Response:
    wav = app.state.assistant.get_audio(name)
    if wav is None:
        raise HTTPException(status_code=404, detail="Аудио не найдено")
    return Response(content=wav, media_type="audio/wav")
