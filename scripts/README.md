# Development scripts

- `acquire_data.py` — acquire the pinned CiteULike-a revision.
- `smoke_backend.py` — verify the complete API workflow against locally generated catalog and model artifacts using a temporary database. Run from the repository root with `python -m scripts.smoke_backend`.
- `test_frontend.py` — launch an isolated temporary backend and run the compiled React interface's Playwright browser tests. Requires the locally generated data/model artifacts, frontend lockfile dependencies, a production build and Chromium. See [frontend setup](../frontend/README.md).
