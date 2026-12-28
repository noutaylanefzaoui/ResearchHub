# ResearchHub frontend

React + Vite; see [M8 implementation and integration](../docs/frontend.md).

## Local development

The API must be running with the processed CiteULike-a catalog and generated M3
model artifacts. From the repository root (with the Python environment active):

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173. Register a new researcher with an email and password,
add research interests, browse papers, save a publication, and inspect the
updated recommendations. The catalog/model are shared read-only; accounts,
sessions and bookmarks are stored in SQLite by the backend.

Use Node.js 24 LTS or a compatible Node version matching `package.json`.
`npm ci` installs the exact lockfile, rather than updating dependencies.

## Production build and local preview

```bash
npm run build
npm run preview
```

Open http://127.0.0.1:4173. This is a local preview, not a production hosting
configuration. Both Vite servers proxy `/api`, `/health` and `/ready` to
http://127.0.0.1:8000 by default; override `RESEARCHHUB_API_TARGET` if needed.

## Browser integration tests

Install the test browser once (from `frontend/`):

```bash
npx playwright install chromium
npm run build
```

Stop any running Vite preview on port 4173. From the repository root, activate
the Python environment and run:

```bash
python -m scripts.test_frontend
```

The runner starts an isolated FastAPI instance on a loopback port with a
temporary SQLite database. It requires the local processed dataset and M3
artifacts, but it does not modify the main application database or the offline
experiment partitions. Generated screenshots/traces are ignored by Git.
