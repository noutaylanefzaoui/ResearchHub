"""Integration tests with a miniature real ML index and an isolated SQLite file."""

import asyncio
from contextlib import contextmanager
import sqlite3
import time
import numpy as np
import pytest
from scipy import sparse
import httpx

from backend.app.database import Database
from backend.app.main import create_app
from backend.app.security import hash_password, token_hash, verify_password
from ml.advanced import Recommender
from ml.content import ContentConfig, ContentFeatures


@contextmanager
def api_client(application):
    """Run lifespan and requests via the pinned HTTPX ASGI transport."""
    with asyncio.Runner() as runner:
        lifespan = application.router.lifespan_context(application)
        runner.run(lifespan.__aenter__())
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                   base_url="http://test")

        class Client:
            def request(self, method, path, **kwargs):
                return runner.run(client.request(method, path, **kwargs))

            def __getattr__(self, method):
                return lambda path, **kwargs: self.request(method.upper(), path, **kwargs)

        try:
            yield Client()
        finally:
            runner.run(client.aclose())
            runner.run(lifespan.__aexit__(None, None, None))


def fixture_engine(db):
    texts = ["ocean coral biology", "ocean coral reefs", "neural networks learning", "ocean ecology"]
    texts += ["galaxy telescope astronomy", "galaxy astronomy", "neural classification",
              "marine fish ocean", "machine learning neural", "solar galaxy",
              "astronomy galaxy stars", "fish ecology", "learning classification",
              "neural graphs", "shared 100% value", "another title"]
    features = ContentFeatures.fit(texts, ContentConfig(min_df=1, n_components=3))
    history = np.zeros((4, len(texts)), dtype=np.float32)
    for row, papers in enumerate([[0, 1, 7], [0, 3, 11], [2, 4, 8], [2, 5, 13]]):
        history[row, papers] = 1
    db.install_catalog([(i, str(i+1), title, f"Abstract {title}") for i, title in enumerate(texts)],
                       [(0, "marine"), (1, "computing"), (2, "stars")],
                       [(i, tag) for tag, ids in enumerate([[0, 1, 3, 7, 11], [2, 6, 8, 12, 13], [4, 5, 9, 10]])
                        for i in ids], "fixture-v1")
    return Recommender(features, sparse.csr_matrix(history), q=20, alpha=.5, weight=.7)


@pytest.fixture
def app(tmp_path):
    return create_app(tmp_path / "test.sqlite3", fixture_engine)


@pytest.fixture
def client(app):
    with api_client(app) as client:
        yield client


def register(client, email="alice@example.com", name="Alice", password="test-password-01"):
    r = client.post("/api/auth/register", json=dict(email=email, name=name, password=password))
    assert r.status_code == 201, r.text
    payload = r.json()
    assert set(payload) == {"access_token", "token_type", "expires_in"}
    assert r.headers["cache-control"] == "no-store"
    return {"Authorization": "Bearer " + payload["access_token"]}


def test_password_security():
    a, b = hash_password("password1"), hash_password("password1")
    assert a != b and verify_password("password1", a) and not verify_password("password2", a)
    assert "password1" not in a


def test_authentication(client, app):
    headers = register(client, " Alice@Example.com ")
    profile = client.get("/api/me", headers=headers).json()
    assert profile["email"] == "alice@example.com" and profile["name"] == "Alice"
    assert set(profile) == {"id", "email", "name", "interests", "bookmark_count", "keywords", "topics", "top_tags"}
    credentials = {"email": "ALICE@example.com", "password": "test-password-01"}
    assert client.post("/api/auth/register", json=dict(credentials, name="Duplicate")).status_code == 409
    assert client.post("/api/auth/login", json=dict(credentials, password="wrong-pass")).status_code == 401
    assert client.post("/api/auth/login", json=dict(credentials, email="missing@example.com")).status_code == 401
    login = client.post("/api/auth/login", json=credentials)
    assert login.status_code == 200
    second = {"Authorization": "Bearer " + login.json()["access_token"]}
    with app.state.db.connect() as conn:
        assert conn.execute("SELECT password_hash FROM researchers").fetchone()[0].startswith("pbkdf2_sha256$")
        assert conn.execute("SELECT token_hash FROM sessions WHERE token_hash=?",
                            (token_hash(headers["Authorization"][7:]),)).fetchone()
        assert conn.execute("SELECT 1 FROM sessions WHERE token_hash=?", (headers["Authorization"][7:],)).fetchone() is None
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/me", headers=headers).status_code == 401
    assert client.get("/api/me", headers=second).status_code == 200
    with app.state.db.connect() as conn:
        conn.execute("UPDATE sessions SET expires_at=?", (int(time.time()) - 1,))
    assert client.get("/api/me", headers=second).status_code == 401


@pytest.mark.parametrize("method,path", [("GET", "/api/me"), ("PUT", "/api/me"),
    ("GET", "/api/papers"), ("GET", "/api/papers/0"), ("GET", "/api/tags"),
    ("GET", "/api/bookmarks"), ("PUT", "/api/bookmarks/0"), ("DELETE", "/api/bookmarks/0"),
    ("GET", "/api/recommendations"), ("POST", "/api/auth/logout")])
def test_protected_routes(client, method, path):
    response = client.request(method, path, json={"name": "x", "interests": ""} if path == "/api/me" and method == "PUT" else None)
    assert response.status_code == 401


def test_bad_input_and_injection(client):
    rejected = client.post("/api/auth/register", json={"name": "A", "email": "invalid", "password": "secret"})
    assert rejected.status_code == 422 and "secret" not in rejected.text and '"input"' not in rejected.text
    headers = register(client)
    assert client.put("/api/me", headers=headers, json={"name": "X", "interests": "", "id": 99}).status_code == 422
    assert client.get("/api/papers", headers=headers, params={"q": "' OR 1=1 --"}).json()["total"] == 0
    assert client.get("/api/papers", headers=headers, params={"q": "%"}).json()["total"] == 1
    assert client.get("/api/papers", headers=headers, params={"limit": 51}).status_code == 422
    assert client.get("/api/recommendations", headers=headers, params={"mode": "unknown"}).status_code == 422
    assert client.get("/api/papers/999", headers=headers).status_code == 404
    assert client.put("/api/bookmarks/999", headers=headers).status_code == 404
    assert client.get("/api/papers/-1", headers=headers).status_code == 422


def test_discovery(client):
    headers = register(client)
    assert client.get("/ready").json() == {"status": "ready", "papers": 16}
    page = client.get("/api/papers", headers=headers, params={"limit": 3, "offset": 2}).json()
    assert page["total"] == 16 and [p["paper_id"] for p in page["items"]] == [2, 3, 4]
    title = client.get("/api/papers", headers=headers, params={"q": "CORAL", "field": "title"}).json()
    assert [p["paper_id"] for p in title["items"]] == [0, 1]
    abstract = client.get("/api/papers", headers=headers, params={"q": "Abstract", "field": "abstract"}).json()
    assert abstract["total"] == 16
    tag = client.get("/api/papers", headers=headers, params={"q": "marine", "field": "tag"}).json()
    assert tag["total"] == 5
    filtered = client.get("/api/papers", headers=headers, params={"tag_id": 0, "q": "coral"}).json()
    assert filtered["total"] == 2
    assert client.get("/api/tags", headers=headers, params={"q": "mar"}).json()["items"] == [{"tag_id": 0, "tag": "marine"}]
    paper = client.get("/api/papers/0", headers=headers).json()
    assert paper["abstract"] and paper["tags"] and not paper["saved"]


def test_isolation_and_bookmark_persistence(client, app):
    alice, bob = register(client), register(client, "bob@example.com", "Bob")
    assert client.put("/api/me", headers=alice, json={"name": "Edited", "interests": "ocean coral"}).status_code == 200
    for _ in range(2):
        assert client.put("/api/bookmarks/0", headers=alice).status_code == 204
    assert client.put("/api/bookmarks/2", headers=bob).status_code == 204
    assert client.delete("/api/bookmarks/0", headers=bob).status_code == 204
    assert client.get("/api/papers/0", headers=alice).json()["saved"]
    assert not client.get("/api/papers/0", headers=bob).json()["saved"]
    assert client.get("/api/bookmarks", headers=alice).json()["total"] == 1
    assert [item["paper_id"] for item in client.get("/api/bookmarks", headers=bob).json()["items"]] == [2]
    profile = client.get("/api/me", headers=alice).json()
    assert profile["interests"] == "ocean coral" and profile["bookmark_count"] == 1
    assert profile["keywords"] and profile["topics"] and profile["top_tags"] == [{"tag_id": 0, "tag": "marine", "count": 1}]
    assert client.get("/api/me", headers=bob).json()["interests"] == ""
    # Re-open the same file using an independently created application.
    with api_client(create_app(app.state.db.path, fixture_engine)) as restarted:
        assert restarted.get("/api/me", headers=alice).json() == profile
        assert restarted.delete("/api/bookmarks/0", headers=alice).status_code == 204
        assert restarted.get("/api/bookmarks", headers=alice).json()["total"] == 0


def test_recommendations_and_cold_start(client, app):
    headers = register(client)
    result = client.get("/api/recommendations", headers=headers).json()
    assert result["mode"] == "popularity"
    assert all(r["evidence"]["source"] == "popularity" for r in result["items"])
    profile = client.put("/api/me", headers=headers, json={"name": "Alice", "interests": "ocean coral"}).json()
    assert profile["keywords"]
    content = client.get("/api/recommendations", headers=headers).json()
    assert content["mode"] == "content" and content["items"][0]["paper_id"] in (0, 1)
    assert client.put("/api/bookmarks/0", headers=headers).status_code == 204
    assert client.get("/api/recommendations", headers=headers).json()["mode"] == "hybrid"
    for mode in ("popularity", "content", "collaborative", "hybrid", "diverse"):
        result = client.get("/api/recommendations", params={"mode": mode}, headers=headers).json()
        items = result["items"]
        ids = [r["paper_id"] for r in items]
        assert len(set(ids)) == 10 and 0 not in ids
        assert all(r["explanation"] and r["evidence"] and not r["saved"] for r in items)
        assert [r["rank"] for r in items] == list(range(1, 11))
        assert ids == [r["paper_id"] for r in app.state.engine.recommend([0], "ocean coral", mode=mode)]
    for i in range(1, 6):
        client.put(f"/api/bookmarks/{i}", headers=headers)
    assert client.get("/api/recommendations", headers=headers).json()["mode"] == "diverse"


def test_missing_artifacts(tmp_path):
    with api_client(create_app(tmp_path / "empty.sqlite3", lambda db: None)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        headers = register(client)
        assert client.get("/api/me", headers=headers).status_code == 200
        assert client.get("/api/recommendations", headers=headers).status_code == 503


def test_catalog_integrity(tmp_path):
    db = Database(tmp_path / "constraint.sqlite3")
    db.initialize()
    fixture_engine(db)
    with pytest.raises(ValueError, match="Catalog mismatch"):
        db.install_catalog([], [], [], "different")
    with pytest.raises(sqlite3.IntegrityError), db.connect() as conn:
        conn.execute("INSERT INTO bookmarks(researcher_id,paper_id) VALUES (999,0)")
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 16
