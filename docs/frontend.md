# M8 — Frontend and integration

## Objective and design

Connect the validated FastAPI/SQLite system to a functional React interface,
without duplicating recommendation algorithms or introducing external APIs.
The frontend is the presentation layer of the existing three-layer modular
monolith. It consumes JSON, manages view state and presents backend evidence.

- **React** organizes the UI into reusable components (authentication,
  workspace, publication card, dialog, profile form, result state).
- **Vite** provides local development and a reproducible bundled asset build.
  Its same-origin proxy forwards API requests to the local backend; no
  permissive CORS or additional backend server is required for local use.
- **JavaScript fetch** handles the HTTP/JSON contract through one API helper.
  Hooks manage loading, errors, request cancellation and refresh after
  mutations. Hash navigation keeps the four views addressable without a router
  dependency. The UI re-fetches results and profiles after bookmarks or edits.
- **Lucide** provides consistent vector icons; **Playwright** is a development
  dependency for automated integration verification. Package versions are
  pinned in package.json and the npm lockfile. No new ML dependencies or
  JavaScript scoring logic were introduced.

## Functional mapping

| Researcher-facing view | Backend contract and purpose |
| --- | --- |
| Register / sign in / sign out | POST auth endpoints; bearer token; per-account persistence |
| For you | GET /api/recommendations; automatic cold-start selection or explicit popularity, content, collaborative, hybrid, and diversity-aware mode; ordered Top-10 suggestions with server evidence |
| Discover papers | GET /api/papers and /api/tags; searchable title, abstract and tags; exact tag filtering and pagination |
| Publication details | GET /api/papers/{paper_id}; full available abstract, CiteULike ID and tags |
| Saved papers | GET /api/bookmarks, PUT/DELETE /api/bookmarks/{paper_id}; account-specific library and profile signal |
| Research profile | GET/PUT /api/me; update name and stated interests, inspect extracted keywords, latent topic descriptors and saved-paper tag counts |
| Status | GET /ready; report engine availability; retry on failure |

The UI uses the live M7 service, which uses the frozen validation-selected
configuration and historical training-plus-validation reference. The rank,
actual returned mode and explanation are supplied by the backend. The interface
does not reinterpret a score as a probability, invent evidence or use test
labels. If a requested method falls back, the response mode and explanation
are displayed. Adding a bookmark excludes it from subsequent recommendations.

A responsive sidebar, readable cards, search and filtering, native dialog,
empty/error/loading states and keyboard focus support make the interface
practical on desktop and mobile. Stored data remains in SQLite. The token is
stored in tab-scoped sessionStorage so reloading preserves the session; the
client clears it when an authenticated request returns 401, or on sign-out.

## Reproduction and verification

Follow [frontend setup](../frontend/README.md). Run the backend and React
development server separately or use Vite's local production-build preview.

The Python integration runner starts a temporary SQLite database on an
available loopback port, waits until /ready succeeds, then starts Playwright.
Tests use the compiled frontend and real API/catalog/model artifacts, not
mock recommendation lists. One synthetic HTTP 503 is injected during the mobile
test to verify the error and retry behavior. The temporary server and DB are
removed afterward; test screenshots and traces are ignored by Git.

The browser suite covers registration, login, incorrect credentials, revocation
and expired sessions; search and exact tag filter, empty results, paging,
abstract dialog, bookmarking, reload persistence and two-account isolation;
cold start, all five selectable engines, Top-10 evidence, saved-paper exclusion,
mobile navigation and layout, error handling and retry. It also checks for
uncaught JavaScript errors during the desktop workflow.

## Actual verification results

Verified on December 28, 2026 with Python 3.12.16, Node.js 24.24.0 and
npm 11.21.3:

| Check | Observed result |
| --- | --- |
| `npm ci` | Successful clean dependency installation from the lockfile |
| `npm run build` | Successful Vite production bundle |
| `python -m pytest -q` | 96 passed (9.25 s) |
| `python -m scripts.test_frontend` | 3 passed (9.4 s), real API and temporary DB |
| Visual inspection | Desktop and 390 × 844 mobile UI reviewed |

The initial browser runs exposed two incorrect test assumptions and a
sign-out integration bug (the client used GET instead of POST). The final run
passed after the tests were corrected and the client now uses POST, and directly
asserts that the revoked token returns HTTP 401. The test environment's
standard Playwright browser download was blocked, so the final browser tests
used an externally installed Chromium executable through the optional
`RESEARCHHUB_CHROMIUM` override. The project retains Playwright's standard
browser installation instructions; this environment-specific binary is not
committed. All results above were observed rather than inferred.

## Limitations and decisions for the report

- The dataset provides titles, abstracts and tags; structured authors, dates,
  DOI and genuine full-text articles are not available. The UI does not
  fabricate those metadata or claim it identifies recent topics chronologically.
- Browser testing is local Chromium coverage at desktop and phone-sized
  viewports, not exhaustive cross-browser, usability, or accessibility auditing.
- SessionStorage makes a token accessible to same-origin JavaScript; this is a
  local university prototype, not a production authentication/security
  assurance. Internet deployment would require TLS, a hardened hosting and
  session design, further security review and appropriate privacy controls.
- UI integration is separate from offline model evaluation; M6 metrics and
  model selection are unchanged. M9 will finalize the report, demonstration and
  submission package.
