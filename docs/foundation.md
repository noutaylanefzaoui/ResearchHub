# M1 — Project foundation

Date: 2026-12-25

## Scope

Initialize a modular, reproducible project. The application is a minimal API scaffold; no dataset processing, ML training, evaluation, authentication, persistence schema or frontend has been implemented.

## Technical decisions

- Python 3.12 was selected and verified in an isolated virtual environment.
- FastAPI exposes a lightweight health check; Uvicorn is the development server.
- SQLite uses the built-in Python driver during the smoke test. Persistent application tables will be created in the backend milestone.
- Pandas, NumPy, SciPy, scikit-learn, Matplotlib and Seaborn are installed for later data and ML work.
- Pytest runs repeatable smoke and unit tests. HTTPX ASGITransport exercises the FastAPI application in-process without a running server and avoids a deprecated Starlette test-client dependency route.
- Direct dependencies are listed in requirements.in. requirements.txt is a complete version-pinned freeze of the resolved environment; a clean second environment reproduced the same freeze.
- React/Vite is reserved in frontend/; UI setup is deferred to the frontend milestone, as specified in the roadmap.
- Git branch is main. Only original source and documentation are intended for a public repository; the supplied assignment PDF, dataset, secrets, local databases, caches and generated artifacts are excluded. No license has been selected.

## Verified evidence

Environment: Python 3.12.16, SQLite 3.55.0, Git 2.56.1, Node.js 24.24.0, npm 11.21.3.

| Check | Observed outcome |
| --- | --- |
| Install direct pinned dependencies in a new venv | Successful |
| pip check | No broken requirements found |
| pytest -q | 11 passed, 0 warnings (2.78 seconds) |
| Install requirements.txt in a separate clean venv | Successful |
| pip check in fresh venv | No broken requirements found |
| pytest -q in fresh venv | 11 passed, 0 warnings (2.76 seconds) |
| Compare pip freeze against requirements.txt | Exact match (diff exit 0) |
| git check-ignore for .venv, raw data, artifacts, environment file, SQLite DB and assignment path | All sample paths ignored |

Test coverage: imports for nine direct application/ML libraries, one HTTP health response, one in-memory SQLite round trip. These are foundation checks, not tests of recommendation correctness or experimental performance.

## GitHub status

The connected GitHub account identity was verified and the user authorized a public repository named ResearchHub. At preparation of this record, the repository API lookup returned 404, the GitHub CLI was unauthenticated, and the website requested sign-in. The local repository can be committed independently of remote access. Remote publication and commit verification remain a separate completion gate.

## Next milestone

Only after remote publication has been verified: pinned CiteULike-a dataset acquisition, formal EDA, data quality checks, ID mapping and deterministic split implementation.

## Publication verification (2026-12-26)

The student completed publication. The verified remote main commit is `42943eff7c39305798d2b2f5de1b4653ea123452`. Its source tree exactly matched the original tested foundation; all 11 tests passed again. M1 is complete.
