"""Verify foundation infrastructure without requiring data or trained models."""

import asyncio
import importlib
import sqlite3

import httpx
import pytest

from backend.app.main import app


@pytest.mark.parametrize(
    "module",
    ["fastapi", "uvicorn", "pandas", "numpy", "scipy", "sklearn",
     "matplotlib", "seaborn", "httpx"],
)
def test_approved_dependency_imports(module: str) -> None:
    assert importlib.import_module(module) is not None


def test_health_endpoint() -> None:
    async def request_health() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/health")

    response = asyncio.run(request_health())
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sqlite_round_trip() -> None:
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE smoke (value TEXT NOT NULL)")
        database.execute("INSERT INTO smoke VALUES (?)", ("ready",))
        assert database.execute("SELECT value FROM smoke").fetchone() == ("ready",)
