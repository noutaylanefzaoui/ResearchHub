"""Acquire exactly the approved CiteULike-a source revision into ignored storage."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

SOURCE = "https://github.com/js05212/citeulike-a.git"
REVISION = "91b603922d7f2d3db18071d4798bf78c9c5d1680"


def git(*args: str, cwd: Path | None = None) -> str:
    command = ["git"]
    # Use the configured trusted CA bundle when present; never disable TLS verification.
    if os.environ.get("SSL_CERT_FILE"):
        command += ["-c", f"http.sslCAInfo={os.environ['SSL_CERT_FILE']}"]
    return subprocess.check_output(command + list(args), cwd=cwd, text=True).strip()


def acquire(destination: Path) -> None:
    if destination.exists():
        if not (destination / ".git").exists():
            raise ValueError(f"Refusing to overwrite existing non-Git directory: {destination}")
        if git("remote", "get-url", "origin", cwd=destination) != SOURCE:
            raise ValueError("Existing checkout has a different source remote.")
        if git("status", "--porcelain", cwd=destination):
            raise ValueError("Existing dataset checkout is modified; refusing to overwrite it.")
        if git("rev-parse", "HEAD", cwd=destination) != REVISION:
            raise ValueError("Existing checkout is not the pinned revision; use a new destination.")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "-c", "core.autocrlf=false", "--no-checkout", SOURCE, str(destination))
        git("checkout", "--detach", REVISION, cwd=destination)
    actual = git("rev-parse", "HEAD", cwd=destination)
    if actual != REVISION:
        raise ValueError(f"Unexpected source revision: {actual}")
    print(f"CiteULike-a verified: {actual} at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/raw/citeulike-a"))
    acquire(parser.parse_args().destination)
