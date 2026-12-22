"""Асинхронный клиент мока клиники (stand)."""

from __future__ import annotations

import httpx

from voice import config


async def get_clinic() -> dict:
    """GET /clinic: название, сегодняшняя дата и режим работы клиники."""
    async with httpx.AsyncClient(
        base_url=config.STAND_URL, timeout=10.0, trust_env=False
    ) as client:
        response = await client.get("/clinic")
        response.raise_for_status()
        return response.json()
