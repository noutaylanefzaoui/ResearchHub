# M7 — Backend and database

## Purpose and boundaries

FastAPI exposes the application layer. The SQLite database stores real registered
researchers, explicit interests, sessions and selected publications. Imported
catalog metadata is read-only through the public API. The service calls the
existing ML layer; historical CiteULike user IDs never become login accounts.
No external recommendation service or new package is required. The live model
uses 166,025 training-plus-validation interactions and the 5,551 historical
reference researchers. M6 test labels, full interaction tables and split metadata
are not read by backend startup or recommendation requests. New accounts influence
their own query profiles; their bookmarks do not modify the historical index.

## Local setup

Run from the repository root inside the pinned Python 3.12 environment:

```bash
python scripts/acquire_data.py
python -m ml.data_pipeline
python -m experiments.content_validation
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

M3 regenerates the text artifacts; M4–M6 selected settings and the recorded
evaluation are versioned. There is no need to rerun final test evaluation to
start the application. Catalog/training/validation CSV fingerprints and content
metadata/configuration must match the approved inputs. Locally generated feature
arrays can have small numerical differences across BLAS/platforms. Only load
trusted, locally generated joblib artifacts. CSV generation explicitly uses LF
line endings, and acquisition disables Git autocrlf for new dataset checkouts.
If an older checkout has converted line endings and provenance fails, preserve
it separately and acquire a fresh pinned checkout before rebuilding.

Startup creates the database in `data/app/researchhub.sqlite3` by default
(ignored by Git). Use `RESEARCHHUB_DB` to choose a different local path.
The catalog import is transactional and idempotent; a different catalog
fingerprint or row counts require an explicit migration. Existing bookmarks
are never silently remapped. Missing data/artifacts leave auth and `/health`
available while catalog/model operations return 503. A conflicting or corrupt
configuration fails startup rather than serving a misaligned catalog.
Open http://127.0.0.1:8000/docs for the interactive OpenAPI documentation and
http://127.0.0.1:8000/ready for actual catalog/model readiness.

## Data model

| Table | Role |
|---|---|
| researchers | Unique normalized email, name, password hash, explicit interests |
| sessions | Hashed bearer token, researcher foreign key, expiry |
| papers | Canonical paper_id, external CiteULike ID, title and abstract |
| tags | Supplied tag labels, canonical tag IDs |
| paper_tags | Many-to-many catalog associations |
| bookmarks | Account-specific selected papers and UTC saved_at |
| catalog_info | Fingerprint of the imported catalog and tag files |

Connections enforce foreign keys, use transactions and close after each
operation. WAL permits concurrent readers, with a ten-second busy timeout.
Composite keys prevent duplicate bookmarks and tag links. Registered users are
isolated from historical interactions and from each other's saved selections.
Bookmarks represent selected/previously read papers. No invented author, DOI,
journal, publication date, recency or negative preferences are presented.

Passwords are salted PBKDF2-HMAC-SHA256 with 600,000 iterations and constant-time
digest comparison. A new random token is returned after registration or login.
Only its SHA-256 digest and expiry are stored in SQLite; sessions expire after
24 hours and logout revokes the current token. Authorization is via
`Authorization: Bearer <access_token>`, never a caller-supplied researcher ID.
API responses use Cache-Control: no-store; malformed input errors omit raw
values, including passwords. Emails are normalized and syntax-checked;
ownership/email delivery is not verified. This is a simplified local academic
app. It lacks production rate limiting, email verification, account recovery,
TLS termination and a complete security review. Bind locally. Do not deploy
publicly without appropriate security controls. A Vite same-origin dev proxy
for /api avoids broad CORS and will be configured in M8.

## API contract

All /api paths except registration and login require the bearer token.
The token is valid across restarts until logout/expiry. Use the account from
the credential; there are no routes to query another account's ID.

| Method and path | Input / output |
|---|---|
| GET /health | Process reachable |
| GET /ready | 200 with catalog size, or 503 |
| POST /api/auth/register | {name,email,password}; 201 session |
| POST /api/auth/login | {email,password}; 200 session |
| POST /api/auth/logout | 204, revoke current session |
| GET /api/me | id, email, name, interests, bookmark_count, keywords, topics, top_tags |
| PUT /api/me | {name,interests}; updated profile |
| GET /api/papers | q, field=all/title/abstract/tag, optional tag_id, limit, offset |
| GET /api/tags | q, limit, offset; tag suggestions |
| GET /api/papers/{paper_id} | Title, abstract, actual tags and saved state |
| GET /api/bookmarks | limit, offset; only caller's bookmarks |
| PUT /api/bookmarks/{paper_id} | Idempotent save, 204 |
| DELETE /api/bookmarks/{paper_id} | Idempotent removal, 204 |
| GET /api/recommendations | mode=auto/popularity/content/collaborative/hybrid/diverse |

Register and login return `access_token`, `token_type="bearer"` and
`expires_in=86400`. Profile updates use complete name and interests fields.
Search and bookmark lists return items, total, limit and offset. Page size is
1–50 (default 20), stable ascending canonical ID. Search uses parameterized
SQLite substring matching with literal wildcard escaping (case-insensitive
for ASCII under default LIKE behavior). Tags can be matched by substring or
filtered by exact ID. Data is displayed without invented metadata.

Paper objects contain paper_id, citeulike_id, title, abstract, tags
([{tag_id,tag}]), saved. Recommendation responses additionally contain
requested_mode, mode and items in exact rank order. Each item includes
rank (1-based), score (pre-reranking model score), explanation and structured
evidence. Scores are method-specific, not probabilities. Keep server order.
The evidence source may be a fallback even when a different mode was requested.
There is no separate explanation-generation request.

Status codes: 401 invalid or expired session/credentials; 404 unknown paper;
409 duplicate email or recommendations stale due to concurrent bookmarking;
422 invalid request; 503 missing catalog/model. Empty results are valid.
When fewer than ten eligible items remain, return the available items.

## Profile and recommendation decisions

Profile keywords are weighted TF-IDF descriptors; latent topics are signed
LSA directions described by high-loading terms, not predefined topic classes.
Top supplied tags count distinct saved papers carrying each tag, at most ten.
Edits influence the lexical profile via M5's normalized explicit-interest
vector. Derived keywords and topics update on request after saves/removals or
edits, and tag evidence comes from actual catalog associations. Tags are
displayed as profile evidence and search metadata, not injected into the
frozen model's weighting. LSA also measures topic similarity in MMR.

All five modes are explicitly selectable. The default auto mode chooses
popularity for no bookmarks/no interests, content for interests only (with
popularity fallback if unusable), hybrid for 1–5 bookmarks and diverse for
more than five. This cutoff is a practical onboarding heuristic informed
by M6's seeded cold-start experiments, not a validated history-length
threshold. M6 model scores and hyperparameters are unchanged. For automatic
recommendation with an empty profile, report the source honestly. Every mode
excludes saved papers, returns deterministic ranking and uses the M5
evidence rules. M5 already defines equal lexical influence for explicit
interests and bookmark profiles. Full production or human-subject validation
is outside this milestone.

## Verification

- 96 automated tests passed (78 preceding tests, 18 new integration cases).
  Temporary fixture databases use actual small TF-IDF, LSA and KNN models.
- Verified registration, normalized duplicate email rejection, login and
  invalid credentials, salted hashes, hashed tokens, expiry, revocation,
  request validation, SQL wildcard escaping, unauthorized requests, foreign
  keys, catalog mismatch, pagination, tag filtering, profile persistence after
  reopening the DB, account isolation, idempotent bookmarks and all five modes.
- Real catalog smoke: 16,980 papers; title searches for 'machine learning'
  and 'protein' yielded 49 and 916 papers. Two temporary profiles produced
  distinct hybrid lists. Across the initial, interest, seeded and explicit
  mode requests, 15 lists had ten distinct eligible IDs. Explicit-mode lists
  contained explanations/evidence. A second account could not remove the
  first account's bookmark. Logout invalidated only its own credential.
- The same workflow passed through a running Uvicorn loopback server; OpenAPI
  returned 12 paths. The first HTTPX attempt inherited a SOCKS proxy from the
  development environment and failed client initialization; the retry used
  trust_env=False for the local connection without adding dependencies.
- Pip check reported no broken requirements. HTTPX ASGITransport with explicit
  lifespan is used for tests, preserving the foundation's pinned dependencies.
- Reproduce the real-catalog smoke with `python -m scripts.smoke_backend`.
  The script uses temporary storage, never changes your own account database
  and needs previously generated data/artifacts.
- M8 will build and verify the React interface and same-origin API integration.
  Offline M6 throughput and latency are engine benchmarks, not web load tests.
- Regenerated all eight processed CSVs in a separate temporary directory after
  making LF line endings explicit. Each was byte-identical to the M2 outputs.
  Model inputs and held-out evaluation results remain unchanged.
