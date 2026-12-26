"""Minimal API foundation; recommendation features are not yet implemented."""

from fastapi import FastAPI

app = FastAPI(title="ResearchHub", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Check that the application is reachable, not model readiness."""
    return {"status": "ok"}
