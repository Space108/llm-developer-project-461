"""Асинхронный клиент мока клиники (stand)."""

from __future__ import annotations

from datetime import date, datetime

import httpx

from voice import config


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=config.STAND_URL, timeout=10.0, trust_env=False)


async def get_clinic() -> dict:
    """GET /clinic: название, сегодняшняя дата и режим работы клиники."""
    async with _client() as client:
        response = await client.get("/clinic")
        response.raise_for_status()
        return response.json()


async def get_doctors() -> list[dict]:
    """GET /doctors: список врачей клиники."""
    async with _client() as client:
        response = await client.get("/doctors")
        response.raise_for_status()
        return response.json()


async def get_free_slots(doctor_id: str, day: date) -> list[datetime]:
    """GET /slots: свободное время врача на дату."""
    async with _client() as client:
        response = await client.get(
            "/slots", params={"doctor_id": doctor_id, "date": day.isoformat()}
        )
        response.raise_for_status()
        free = response.json().get("free", [])
        return [datetime.fromisoformat(start) for start in free]


async def create_appointment(
    patient: str, doctor_id: str, start: datetime, idempotency_key: str
) -> dict:
    """POST /appointments: создать запись, повтор с тем же ключом вернёт её же."""
    async with _client() as client:
        response = await client.post(
            "/appointments",
            json={
                "patient": patient,
                "doctor_id": doctor_id,
                "start": start.isoformat(timespec="minutes"),
                "idempotency_key": idempotency_key,
            },
        )
        response.raise_for_status()
        return response.json()


async def reschedule_appointment(appointment_id: str, start: datetime) -> dict:
    """PATCH /appointments/{id}: перенести запись на новое время."""
    async with _client() as client:
        response = await client.patch(
            f"/appointments/{appointment_id}",
            json={"start": start.isoformat(timespec="minutes")},
        )
        response.raise_for_status()
        return response.json()


async def cancel_appointment(appointment_id: str) -> dict:
    """DELETE /appointments/{id}: отменить запись."""
    async with _client() as client:
        response = await client.delete(f"/appointments/{appointment_id}")
        response.raise_for_status()
        return response.json()


async def list_appointments(patient: str) -> list[dict]:
    """GET /appointments?patient=...: записи пациента (session_id)."""
    async with _client() as client:
        response = await client.get("/appointments", params={"patient": patient})
        response.raise_for_status()
        return response.json()
