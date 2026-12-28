"""SQLite persistence for live accounts and the read-only publication catalog."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS researchers (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL, password_hash TEXT NOT NULL,
    interests TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, researcher_id INTEGER NOT NULL
        REFERENCES researchers(id) ON DELETE CASCADE,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
CREATE TABLE IF NOT EXISTS papers (
    paper_id INTEGER PRIMARY KEY, citeulike_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL, abstract TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tags (
    tag_id INTEGER PRIMARY KEY, tag TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_tags (
    paper_id INTEGER NOT NULL REFERENCES papers(paper_id),
    tag_id INTEGER NOT NULL REFERENCES tags(tag_id),
    PRIMARY KEY (paper_id, tag_id)
);
CREATE INDEX IF NOT EXISTS paper_tags_tag ON paper_tags(tag_id, paper_id);
CREATE TABLE IF NOT EXISTS bookmarks (
    researcher_id INTEGER NOT NULL REFERENCES researchers(id) ON DELETE CASCADE,
    paper_id INTEGER NOT NULL REFERENCES papers(paper_id),
    saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (researcher_id, paper_id)
);
CREATE TABLE IF NOT EXISTS catalog_info (
    id INTEGER PRIMARY KEY CHECK (id = 1), fingerprint TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        """One connection per operation with commit/rollback and guaranteed close."""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    def install_catalog(self, papers, tags, links, fingerprint):
        """Atomic one-time import. Refuse mismatched IDs to protect saved papers."""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute("SELECT fingerprint FROM catalog_info WHERE id=1").fetchone()
            if previous:
                counts = [conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                          for table in ("papers", "tags", "paper_tags")]
                if previous[0] != fingerprint or counts != [len(papers), len(tags), len(links)]:
                    raise ValueError("Catalog mismatch; an explicit migration is required")
                return
            conn.executemany("INSERT INTO papers VALUES (?, ?, ?, ?)", papers)
            conn.executemany("INSERT INTO tags VALUES (?, ?)", tags)
            conn.executemany("INSERT INTO paper_tags VALUES (?, ?)", links)
            conn.execute("INSERT INTO catalog_info VALUES (1, ?)", (fingerprint,))
