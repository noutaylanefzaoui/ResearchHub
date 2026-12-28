# ResearchHub

An intelligent research paper recommendation system developed as an individual university machine learning project.

ResearchHub explores personalized research-paper recommendations from implicit bookmarking histories in CiteULike-a. The implemented approaches are content-based filtering (TF-IDF and LSA), collaborative filtering (weighted user-based KNN), and hybrid scoring, compared against a training-only popularity baseline. The advanced features are cold-start support, evidence-based explanations, and diversity-aware reranking with MMR.

**Current status:** foundation, reproducible data pipeline, TF-IDF/LSA content recommender, training-only popularity baseline, weighted user-based KNN and hybrid recommender are implemented and validated. Evidence-based explanations, cold start and diversity reranking are implemented. M6 offline evaluation and benchmarking are complete. The M7 FastAPI and SQLite backend is implemented and verified. M8 integrates a responsive React frontend with the real backend. Final delivery (M9) is pending.

## Architecture

| Path | Responsibility |
| --- | --- |
| `frontend/` | React/Vite researcher interface |
| `backend/` | FastAPI application; SQLite persistence |
| `ml/` | Data preparation, feature engineering and recommendation logic |
| `data/` | Local source/processed data, excluded from version control |
| `artifacts/` | Local generated model artifacts, excluded from version control |
| `experiments/` | Reproducible experiment scripts and configurations |
| `tests/` | Automated verification |
| `docs/` | Technical decisions, implementation records and limitations |
| `scripts/` | Repeatable development utilities |

The project uses a three-layer modular monolith. Historical dataset profiles are kept distinct from registered application accounts. Offline evaluation and the live application will share recommendation logic while using separate data contexts.

## Development setup

Use Python 3.12 and Git. SQLite is included with Python. Node.js 24 LTS (or a compatible version listed in `frontend/package.json`) and npm are needed for the React frontend.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

On Windows PowerShell, replace the activation command with:

```powershell
.\.venv\Scripts\Activate.ps1
```

`requirements.in` records direct dependencies; `requirements.txt` pins the resolved Python 3.12 dependency set. Install on a compatible platform, and report any platform-specific dependency issues rather than silently upgrading.

Start the local API (see the dataset and content generation steps below first):

```bash
python -m uvicorn backend.app.main:app --reload
```

Visit http://127.0.0.1:8000/health for availability, http://127.0.0.1:8000/ready for catalog and model readiness, and http://127.0.0.1:8000/docs for interactive API documentation. The local SQLite file is created automatically. See the [M7 backend setup and API contract](docs/backend.md).

## Dataset provenance

Data source: [CiteULike-a, pinned revision](https://github.com/js05212/citeulike-a/tree/91b603922d7f2d3db18071d4798bf78c9c5d1680). No dataset is distributed from this repository. Acquire it yourself and regenerate the processed data:

```bash
python scripts/acquire_data.py
python -m ml.data_pipeline
```

See [Data pipeline and quality audit](docs/data_pipeline.md) for actual counts, quality decisions, split protocol and source fingerprints.

## Content recommendation validation

With the processed dataset available:

```bash
python -m experiments.content_validation
python -m pytest -q
```

The script fits text features, derives training-only researcher profiles, compares the approved lexical/semantic weight candidates against popularity, and saves validation results and model artifacts locally. It does not access the final test partition. See [M3 content engine](docs/content_engine.md).

## Collaborative and hybrid recommendation validation

After regenerating the M3 artifacts and processed dataset:

```bash
python -m experiments.hybrid_validation
python -m pytest -q
```

The experiment validates neighborhood size, freezes it, then selects the content weight by mean NDCG@10. It reproduces the M3 baseline and content metrics without opening final test labels. See [M4 collaborative and hybrid engine](docs/hybrid_engine.md).

## Documentation

- [Foundation and technical decision record](docs/foundation.md)
- [Experiment protocol](experiments/README.md)
- [Data pipeline and quality audit](docs/data_pipeline.md)

See the [measured content validation results](docs/content_engine.md#actual-results) and [M4 comparison](docs/hybrid_engine.md#actual-results). See the [held-out evaluation and benchmarks](docs/evaluation.md).

## Advanced recommendations

After M4, run `python -m experiments.diversity_validation` and `python -m pytest -q`.
See [M5 explanations, cold start and diversity](docs/advanced.md) for usage,
model selection, evidence rules and limitations.

## Final experiments

The [M6 technical report](docs/evaluation.md) compares five methods, cold-start
behavior and performance. See [reproduction instructions](experiments/README.md#reproducing-m6).

## Backend verification

After generating the processed dataset and M3 artifacts:

```bash
python -m pytest -q
python -m scripts.smoke_backend
```

The smoke script uses a temporary database and two isolated accounts. The live backend uses the frozen M6 configuration and train-plus-validation reference. See [backend documentation](docs/backend.md).

## Frontend integration

With the API running on port 8000, start the interface from a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173. Register a researcher, explore publications, edit
interests, save papers, and compare recommendation methods. For a local
production-build preview, run `npm run build` followed by `npm run preview`.

See [frontend setup](frontend/README.md) and [M8 technical documentation](docs/frontend.md)
for the interface, test procedure, and limitations.
