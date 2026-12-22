"""Приёмка: прогон сценариев разговора против запущенного ассистента.

    make stand   # мок клиники на :8100
    make api     # ассистент на :8000 (без ASR_PROVIDER=fixture, живой GigaAM)
    make scenarios

Каждый сценарий из data/scenarios.yaml - разговор одного пациента: реплики
уходят в POST /turns файлами из data/scenarios/, источник ответа из журнала
хода сверяется с ожидаемым. После реплик-действий дожидаемся фонового
сообщения. В конце печатаем долю заготовок, медиану и максимум задержки
по этапам и среднее число токенов LLM на сгенерированных ответах.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_FILE = ROOT / "data" / "scenarios.yaml"
AUDIO_DIR = ROOT / "data" / "scenarios"
API = os.environ.get("API_URL", "http://127.0.0.1:8000")
STAND = os.environ.get("STAND_URL", "http://127.0.0.1:8100")
STAGES = ("asr", "route", "llm", "tts", "total")
WAIT_SECONDS = 30

api = httpx.Client(base_url=API, timeout=120, trust_env=False)
stand = httpx.Client(base_url=STAND, timeout=30, trust_env=False)


def background_count(session_id: str) -> int:
    messages = api.get(f"/sessions/{session_id}/messages").json()
    return sum(1 for message in messages if message.get("kind") == "background")


def wait_background(session_id: str, before: int) -> bool:
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        if background_count(session_id) > before:
            return True
        time.sleep(0.3)
    return False


def summarize(records: list[dict]) -> dict:
    """Сводка прогона по записям ходов: доля заготовок, задержки, токены LLM."""
    total = len(records)
    templates = sum(1 for record in records if record["source"] == "template")
    median: dict[str, float] = {}
    maximum: dict[str, int] = {}
    for stage in STAGES:
        values = [record["latency_ms"].get(stage, 0) for record in records]
        median[stage] = float(statistics.median(values)) if values else 0.0
        maximum[stage] = max(values) if values else 0
    generated = [record for record in records if record["source"] == "generated"]
    mean_tokens = (
        sum(record["llm_tokens"] for record in generated) / len(generated)
        if generated
        else 0.0
    )
    mismatches = [record for record in records if record["source"] != record["expected"]]
    return {
        "total": total,
        "templates": templates,
        "template_share": templates / total if total else 0.0,
        "median": median,
        "max": maximum,
        "mean_llm_tokens": mean_tokens,
        "mismatches": mismatches,
    }


def say(session_id: str, audio_name: str) -> dict:
    """Реплика пациента: отправляет WAV, возвращает запись хода с журналом."""
    wav = (AUDIO_DIR / audio_name).read_bytes()
    before = background_count(session_id)
    reply = api.post(
        "/turns",
        data={"session_id": session_id},
        files={"audio": (audio_name, wav, "audio/wav")},
    )
    reply.raise_for_status()
    body = reply.json()
    log = api.get(f"/turns/{body['turn_id']}").json()
    waited = True
    if log.get("source") == "action":
        waited = wait_background(session_id, before)
    return {
        "audio": audio_name,
        "source": log.get("source", ""),
        "transcript": log.get("transcript", ""),
        "text": log.get("text", ""),
        "latency_ms": log.get("latency_ms", {}),
        "llm_tokens": log.get("llm_tokens", 0),
        "background": waited,
    }


def main() -> int:
    stand.post("/reset")
    scenarios = yaml.safe_load(SCENARIOS_FILE.read_text(encoding="utf-8"))
    records: list[dict] = []

    for scenario in scenarios:
        session_id = f"scenarios-{scenario['name']}-{uuid.uuid4().hex[:8]}"
        print(f"Сценарий {scenario['name']}")
        for index, turn in enumerate(scenario["turns"], 1):
            record = say(session_id, turn["audio"])
            record["expected"] = turn["source"]
            record["scenario"] = scenario["name"]
            record["turn"] = index
            records.append(record)
            mark = "ok  " if record["source"] == record["expected"] else "FAIL"
            latency = record["latency_ms"]
            print(
                f'  [{mark}] {index}. {record["audio"]}: '
                f'ожидался {record["expected"]}, получен {record["source"]}, '
                f'всего {latency.get("total", 0)} мс '
                f'(asr {latency.get("asr", 0)}, route {latency.get("route", 0)}, '
                f'llm {latency.get("llm", 0)}, tts {latency.get("tts", 0)})'
            )
            print(f'       распознано: {record["transcript"]}')
            print(f'       ответ: {record["text"]}')

    summary = summarize(records)
    print("\nИтог")
    print(
        f'Ходов: {summary["total"]}, заготовок: {summary["templates"]}, '
        f'доля заготовок: {summary["template_share"] * 100:.1f} %'
    )
    print("Задержка по этапам, мс: медиана / максимум")
    for stage in STAGES:
        print(f'  {stage}: {summary["median"][stage]:.0f} / {summary["max"][stage]}')
    print(f'Токены LLM на сгенерированный ответ (среднее): {summary["mean_llm_tokens"]:.1f}')
    if summary["mismatches"]:
        print("\nРасхождения с ожидаемым источником:")
        for record in summary["mismatches"]:
            print(
                f'  {record["scenario"]} / {record["turn"]} ({record["audio"]}): '
                f'ожидался {record["expected"]}, получен {record["source"]}, '
                f'распознано: {record["transcript"]}'
            )
    else:
        print("\nРасхождений с ожидаемым источником нет.")
    return 1 if summary["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
