import asyncio
import time
from types import SimpleNamespace

from voice import tts


def test_edge_timeout_falls_back_to_piper(monkeypatch):
    calls = 0

    async def hang(text: str) -> bytes:
        nonlocal calls
        calls += 1
        await asyncio.sleep(30)
        return b""

    monkeypatch.setattr(tts, "_edge_mp3", hang)
    monkeypatch.setattr(tts, "EDGE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(tts, "EDGE_ATTEMPTS", 2)
    monkeypatch.setattr(tts.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(tts, "_synthesize_piper", lambda text: b"piper-wav")

    started = time.perf_counter()
    assert tts._synthesize_edge("проверка") == b"piper-wav"
    assert calls == 2
    assert time.perf_counter() - started < 2


def test_edge_success_skips_piper(monkeypatch):
    async def ok(text: str) -> bytes:
        return b"mp3"

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout=b"wav")

    def no_piper(text: str) -> bytes:
        raise AssertionError("Piper не должен вызываться при успешном Edge")

    monkeypatch.setattr(tts, "_edge_mp3", ok)
    monkeypatch.setattr(tts.subprocess, "run", fake_run)
    monkeypatch.setattr(tts, "_synthesize_piper", no_piper)

    assert tts._synthesize_edge("проверка") == b"wav"
