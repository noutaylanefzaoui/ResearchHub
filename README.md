# ResearchHub

An intelligent research paper recommendation system developed as an individual university machine learning project.

ResearchHub will explore personalized research-paper recommendations from implicit bookmarking histories in CiteULike-a. The planned approaches are content-based filtering (TF-IDF and LSA), collaborative filtering (weighted user-based KNN), and hybrid scoring, compared against a training-only popularity baseline. The proposed advanced features are cold-start support, evidence-based explanations, and diversity-aware reranking with MMR.

**Current status:** foundation, reproducible data pipeline, TF-IDF/LSA content recommender and training-only popularity baseline are implemented and validated. Collaborative and hybrid models, final test evaluation and application integration are pending.

## Architecture

| Path | Responsibility |
| --- | --- |
| `frontend/` | React/Vite interface (planned) |
| `backend/` | FastAPI application; SQLite persistence (planned) |
| `ml/` | Data preparation, feature engineering and recommendation logic |
| `data/` | Local source/processed data, excluded from version control |
| `artifacts/` | Local generated model artifacts, excluded from version control |
| `experiments/` | Reproducible experiment scripts and configurations |
| `tests/` | Automated verification |
| `docs/` | Technical decisions, implementation records and limitations |
| `scripts/` | Repeatable development utilities |

The project uses a three-layer modular monolith. Historical dataset profiles will be kept distinct from registered application accounts. Offline evaluation and the live application will share recommendation logic while using separate data contexts.

## Development setup

Use Python 3.12 and Git. SQLite is included with Python. Node.js and npm will be required when the React frontend is initialized.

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

Start the minimal API:

```bash
python -m uvicorn backend.app.main:app --reload
```

Visit http://127.0.0.1:8000/health to check API availability. This endpoint is a foundation smoke check, not a trained-model readiness check.

## Dataset provenance

Planned data source: [CiteULike-a, pinned revision](https://github.com/js05212/citeulike-a/tree/91b603922d7f2d3db18071d4798bf78c9c5d1680). No dataset is distributed from this repository. Acquire it yourself and regenerate the processed data:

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

## Documentation

- [Foundation and technical decision record](docs/foundation.md)
- [Experiment protocol](experiments/README.md)
- [Data pipeline and quality audit](docs/data_pipeline.md)

See the [measured validation results](docs/content_engine.md#actual-results). Final test claims remain pending.
