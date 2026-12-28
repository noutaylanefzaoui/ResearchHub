"""ResearchHub REST API; live researchers are isolated from historical profiles."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import sqlite3
import time
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path as PathParam, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app import catalog, security
from backend.app.database import Database
from backend.app.recommendation import ROOT, auto_mode, derived_interests, load_engine
from backend.app.schemas import Credentials, FieldName, Mode, ProfileUpdate, Registration

bearer = HTTPBearer(auto_error=False)
PaperId = Annotated[int, PathParam(ge=0, le=2**31 - 1)]
Limit = Annotated[int, Query(ge=1, le=50)]
Offset = Annotated[int, Query(ge=0, le=10**9)]
SearchText = Annotated[str, Query(max_length=200)]
TagId = Annotated[int | None, Query(ge=0, le=2**31 - 1)]


def unauthorized():
    return HTTPException(401, "Authentication required or session expired",
                         headers={"WWW-Authenticate": "Bearer"})


def database(request: Request):
    return request.app.state.db


def ready_engine(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(503, "Catalog and model artifacts are not ready; see setup instructions")
    return engine


def auth(request: Request,
         credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    if credentials is None or len(credentials.credentials) != 43:
        raise unauthorized()
    digest = security.token_hash(credentials.credentials)
    with database(request).connect() as conn:
        row = conn.execute("""SELECT researcher_id FROM sessions
            WHERE token_hash=? AND expires_at>?""", (digest, int(time.time()))).fetchone()
    if row is None:
        raise unauthorized()
    return (row["researcher_id"], digest)


Account = Annotated[tuple[int, str], Depends(auth)]


def account_profile(request, user_id):
    with database(request).connect() as conn:
        conn.execute("BEGIN")
        row = conn.execute("SELECT id,email,name,interests FROM researchers WHERE id=?", (user_id,)).fetchone()
        known = catalog.paper_ids(conn, user_id)
        tags = catalog.user_tags(conn, user_id)
    engine = getattr(request.app.state, "engine", None)
    derived = derived_interests(engine, known, row["interests"]) if engine else {"keywords": [], "topics": []}
    return {**dict(row), "bookmark_count": len(known), **derived, "top_tags": tags}


def create_app(db_path: Path | None = None, engine_loader=load_engine):
    db = Database(db_path or Path(os.environ.get("RESEARCHHUB_DB", str(ROOT / "data/app/researchhub.sqlite3"))))

    @asynccontextmanager
    async def lifespan(application):
        db.initialize()
        application.state.engine = engine_loader(db)
        yield

    api = FastAPI(title="ResearchHub", version="0.7.0", lifespan=lifespan)
    api.state.db = db
    api.state.engine = None

    @api.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Default validation payloads may echo a submitted password.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]})

    @api.middleware("http")
    async def private_responses(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/ready")
    def readiness(request: Request):
        engine = ready_engine(request)
        return {"status": "ready", "papers": len(engine.pop)}

    @api.post("/api/auth/register", status_code=201)
    def register(body: Registration):
        digest = security.hash_password(body.password)
        with db.connect() as conn:
            try:
                cursor = conn.execute("INSERT INTO researchers(email,name,password_hash) VALUES (?,?,?)",
                                      (body.email, body.name, digest))
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "An account with this email already exists") from exc
            return security.issue_session(conn, cursor.lastrowid)

    @api.post("/api/auth/login")
    def login(body: Credentials):
        with db.connect() as conn:
            row = conn.execute("SELECT id,password_hash FROM researchers WHERE email=?", (body.email,)).fetchone()
            valid = security.verify_password(body.password, row["password_hash"] if row else security.DUMMY_HASH)
            if row is None or not valid:
                raise HTTPException(401, "Invalid email or password", headers={"WWW-Authenticate": "Bearer"})
            return security.issue_session(conn, row["id"])

    @api.post("/api/auth/logout", status_code=204)
    def logout(account: Account):
        with db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash=?", (account[1],))
        return Response(status_code=204)

    @api.get("/api/me")
    def me(request: Request, account: Account):
        return account_profile(request, account[0])

    @api.put("/api/me")
    def edit_profile(body: ProfileUpdate, request: Request, account: Account):
        with db.connect() as conn:
            conn.execute("UPDATE researchers SET name=?, interests=? WHERE id=?",
                         (body.name, body.interests, account[0]))
        return account_profile(request, account[0])

    @api.get("/api/papers")
    def discovery(request: Request, account: Account, q: SearchText = "", field: FieldName = "all",
                  tag_id: TagId = None, limit: Limit = 20, offset: Offset = 0):
        ready_engine(request)
        with db.connect() as conn:
            conn.execute("BEGIN")
            return catalog.search(conn, account[0], q.strip(), field, tag_id, limit, offset)

    @api.get("/api/tags")
    def tags(request: Request, account: Account, q: SearchText = "", limit: Limit = 20, offset: Offset = 0):
        ready_engine(request)
        pattern = catalog.like(q.strip())
        with db.connect() as conn:
            rows = conn.execute("""SELECT tag_id,tag FROM tags WHERE tag LIKE ? ESCAPE '\\'
                ORDER BY tag,tag_id LIMIT ? OFFSET ?""", (pattern, limit, offset))
            return {"items": [dict(row) for row in rows]}

    @api.get("/api/papers/{paper_id}")
    def paper(request: Request, account: Account, paper_id: PaperId):
        ready_engine(request)
        with db.connect() as conn:
            conn.execute("BEGIN")
            rows = catalog.papers_for_ids(conn, [paper_id], account[0])
        if not rows:
            raise HTTPException(404, "Paper not found")
        return rows[0]

    @api.get("/api/bookmarks")
    def bookmarks(request: Request, account: Account, limit: Limit = 20, offset: Offset = 0):
        ready_engine(request)
        with db.connect() as conn:
            conn.execute("BEGIN")
            return catalog.search(conn, account[0], "", "all", None, limit, offset, saved_only=True)

    @api.put("/api/bookmarks/{paper_id}", status_code=204)
    def save_paper(request: Request, account: Account, paper_id: PaperId):
        ready_engine(request)
        with db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute("SELECT 1 FROM papers WHERE paper_id=?", (paper_id,)).fetchone():
                raise HTTPException(404, "Paper not found")
            conn.execute("INSERT INTO bookmarks(researcher_id,paper_id) VALUES (?,?) ON CONFLICT DO NOTHING",
                         (account[0], paper_id))
        return Response(status_code=204)

    @api.delete("/api/bookmarks/{paper_id}", status_code=204)
    def remove_paper(request: Request, account: Account, paper_id: PaperId):
        ready_engine(request)
        with db.connect() as conn:
            conn.execute("DELETE FROM bookmarks WHERE researcher_id=? AND paper_id=?", (account[0], paper_id))
        return Response(status_code=204)

    @api.get("/api/recommendations")
    def recommendations(request: Request, account: Account, mode: Mode = "auto"):
        engine = ready_engine(request)
        with db.connect() as conn:
            conn.execute("BEGIN")
            known = catalog.paper_ids(conn, account[0])
            interests = conn.execute("SELECT interests FROM researchers WHERE id=?", (account[0],)).fetchone()[0]
        selected = auto_mode(known, interests) if mode == "auto" else mode
        # Live accounts are external queries; never supply a historical reference row.
        ranked = engine.recommend(known, interests, mode=selected)
        with db.connect() as conn:
            conn.execute("BEGIN")
            papers = catalog.papers_for_ids(conn, [r["paper_id"] for r in ranked], account[0])
        items = [{**paper, **rank, "rank": position}
                 for position, (paper, rank) in enumerate(zip(papers, ranked, strict=True), 1)]
        if any(item["saved"] for item in items):
            # A concurrent bookmark change invalidated this response. Let the client retry.
            raise HTTPException(409, "Bookmarks changed; refresh recommendations")
        return {"requested_mode": mode, "mode": selected, "items": items}

    return api


app = create_app()
