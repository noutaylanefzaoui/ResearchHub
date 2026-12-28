"""Real-catalog API smoke test with temporary accounts and no persistent test data."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import httpx
from threadpoolctl import threadpool_limits

from backend.app.main import create_app


async def check(client):
    ready = await client.get("/ready")
    assert ready.json() == {"status": "ready", "papers": 16980}, ready.text

    async def signup(name):
        r = await client.post("/api/auth/register", json={
            "name": name, "email": f"{name.lower()}@example.test", "password": "smoke-test-password"})
        assert r.status_code == 201, r.text
        return {"Authorization": "Bearer " + r.json()["access_token"]}

    alice, bob = await signup("Alice"), await signup("Bob")
    async def get(path, headers):
        r = await client.get(path, headers=headers)
        assert r.status_code == 200, r.text
        return r.json()

    initial = await get("/api/recommendations", alice)
    assert initial["mode"] == "popularity" and len({p["paper_id"] for p in initial["items"]}) == 10
    first = await get("/api/papers?field=title&q=machine%20learning", alice)
    second = await get("/api/papers?field=title&q=protein", bob)
    assert first["total"] > 0 and second["total"] > 0
    modes = {}
    for headers, topic, result in [(alice, "machine learning", first), (bob, "protein", second)]:
        edit = await client.put("/api/me", headers=headers, json={"name": topic, "interests": topic})
        assert edit.status_code == 200 and edit.json()["keywords"]
        explicit = await get("/api/recommendations", headers)
        assert explicit["mode"] == "content" and len({p["paper_id"] for p in explicit["items"]}) == 10
        known = result["items"][0]["paper_id"]
        assert (await client.put(f"/api/bookmarks/{known}", headers=headers)).status_code == 204
        assert (await get("/api/me", headers))["bookmark_count"] == 1
        seeded = await get("/api/recommendations", headers)
        seeded_ids = {p["paper_id"] for p in seeded["items"]}
        assert seeded["mode"] == "hybrid" and len(seeded_ids) == 10 and known not in seeded_ids
        check_modes = {}
        for mode in ("popularity", "content", "collaborative", "hybrid", "diverse"):
            ranked = await get(f"/api/recommendations?mode={mode}", headers)
            ids = [p["paper_id"] for p in ranked["items"]]
            assert len(set(ids)) == 10 and known not in ids
            assert all(p["title"] and p["explanation"] and p["evidence"] and not p["saved"] for p in ranked["items"])
            check_modes[mode] = ids
        modes[topic] = check_modes
    assert modes["machine learning"]["hybrid"] != modes["protein"]["hybrid"]
    alice_id = first["items"][0]["paper_id"]
    assert not (await get(f"/api/papers/{alice_id}", bob))["saved"]
    assert (await client.delete(f"/api/bookmarks/{alice_id}", headers=bob)).status_code == 204
    assert (await get(f"/api/papers/{alice_id}", alice))["saved"]
    assert (await client.post("/api/auth/logout", headers=alice)).status_code == 204
    assert (await client.get("/api/me", headers=alice)).status_code == 401
    assert (await client.get("/api/me", headers=bob)).status_code == 200
    return {"catalog_size": 16980, "title_search_matches": [first["total"], second["total"]],
            "profiles": 2, "verified_top10_lists": 15, "distinct_hybrid_profiles": True,
            "bookmark_isolation": True, "logout_revocation": True}


async def main():
    with TemporaryDirectory() as temp:
        app = create_app(Path(temp) / "smoke.sqlite3")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
                print(json.dumps(await check(client), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        asyncio.run(main())
