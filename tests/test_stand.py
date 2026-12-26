"""Контракт HTTP мока: слоты, повторные запросы и атомарность."""

import asyncio
from datetime import date

import httpx
import pytest

from stand import server


@pytest.fixture
def stand(monkeypatch):
    monkeypatch.setenv("CLINIC_TODAY", "2026-12-01")
    monkeypatch.setattr(server, "DELAY", 0.01)
    server.appointments.clear()
    server.by_key.clear()
    yield server
    server.appointments.clear()
    server.by_key.clear()


def client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app),
        base_url="http://clinic",
    )


def payload(key="key1", patient="p1"):
    return {
        "patient": patient,
        "doctor_id": "smirnova",
        "start": next(
            slot for slot in server.day_slots("smirnova", date(2026, 12, 8))
            if server.is_free("smirnova", slot)
        ).isoformat(timespec="minutes"),
        "idempotency_key": key,
    }


def test_post_replay_keeps_original_receipt_after_move_and_cancel(stand):
    async def scenario():
        body = payload()
        async with client() as http:
            initial = await http.post("/appointments", json=body)
            assert initial.status_code == 201
            receipt = initial.json()
            target = next(
                slot for slot in stand.day_slots("smirnova", date(2026, 12, 9))
                if stand.is_free("smirnova", slot)
            ).isoformat(timespec="minutes")
            path = f"/appointments/{receipt['id']}"
            assert (await http.patch(path, json={"start": target})).status_code == 200
            assert (await http.post("/appointments", json=body)).json() == receipt
            assert (await http.get("/appointments")).json()[0]["start"] == target
            assert (await http.delete(path)).status_code == 200
            replay = await http.post("/appointments", json=body)
            assert replay.status_code == 201
            assert replay.json() == receipt
            assert (await http.get("/appointments")).json() == []

    asyncio.run(scenario())


def test_idempotency_key_cannot_be_reused_for_another_patient(stand):
    async def scenario():
        body = payload()
        async with client() as http:
            assert (await http.post("/appointments", json=body)).status_code == 201
            response = await http.post("/appointments", json={**body, "patient": "p2"})
            assert response.status_code == 409
            assert len((await http.get("/appointments")).json()) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("start, status", [
    ("2026-12-09T01:00", 409),
    ("2026-12-09T09:15", 409),
    ("2026-12-06T11:00", 409),
    ("2026-11-30T11:00", 409),
    ("2026-12-09T09:00:15", 422),
    ("2026-02-30T10:00", 422),
    ("2026-12-09T09:00+03:00", 422),
])
def test_patch_requires_same_slot_contract_as_post(stand, start, status):
    async def scenario():
        body = payload()
        async with client() as http:
            record = (await http.post("/appointments", json=body)).json()
            response = await http.patch(f"/appointments/{record['id']}", json={"start": start})
            assert response.status_code == status
            assert (await http.get("/appointments")).json() == [record]
            assert (await http.post(
                "/appointments", json={**body, "start": start, "idempotency_key": "new"}
            )).status_code == status

    asyncio.run(scenario())


def test_concurrent_posts_are_atomic(stand):
    async def scenario():
        body = payload()
        async with client() as http:
            first, replay, rival = await asyncio.gather(
                http.post("/appointments", json=body),
                http.post("/appointments", json=body),
                http.post("/appointments", json={
                    **body, "patient": "p2", "idempotency_key": "key2",
                }),
            )
            # Порядок выполнения конкурентных запросов не фиксирован.
            if first.status_code == 201:
                assert replay.status_code == 201
                assert first.json() == replay.json()
                assert rival.status_code == 409
                expected = first.json()
            else:
                assert first.status_code == replay.status_code == 409
                assert rival.status_code == 201
                expected = rival.json()
            assert (await http.get("/appointments")).json() == [expected]

    asyncio.run(scenario())


def test_past_and_malformed_schedule_queries(stand):
    async def scenario():
        async with client() as http:
            past = await http.get("/slots", params={
                "doctor_id": "smirnova", "date": "2026-11-30",
            })
            assert past.status_code == 200
            assert past.json()["free"] == []
            impossible = await http.get("/slots", params={
                "doctor_id": "smirnova", "date": "2026-02-30",
            })
            assert impossible.status_code == 422

    asyncio.run(scenario())
