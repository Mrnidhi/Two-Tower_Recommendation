# Real-Time Two-Tower Recommendation System

A recommendation system that encodes users and items into embeddings, retrieves candidates via ANN search, and ranks them.

## Architecture

```mermaid
flowchart LR
    subgraph Request ["Request Flow"]
        A[User Request] --> B[FastAPI]
        B --> C[User Tower]
        C --> D[Faiss ANN]
        D --> E[XGBoost/LightGBM Ranker]
        E --> F[Response]
    end

    subgraph Realtime ["Real-Time Events"]
        G[Kafka] --> H[Feature Store]
        H --> C
    end

    subgraph Training ["Training Pipeline"]
        I[Data] --> J[Two-Tower Model]
        J --> K[Item Embeddings]
        K --> L[Faiss Index]
    end
```

## Tech Stack

- PyTorch (Two-Tower model)
- FastAPI (serving)
- Faiss / Annoy (ANN retrieval)
- XGBoost / LightGBM (ranking)
- Kafka (streaming events)
- Redis (caching, feature store)
- Prometheus + Grafana (monitoring)
- Docker Compose (orchestration)
- MLflow (experiment tracking)

## Project Structure

```
├── configs/           # YAML configs, nginx, prometheus
├── scripts/           # Training and evaluation scripts
│   ├── train.py
│   ├── train_movielens.py
│   └── evaluate.py
├── src/
│   ├── config.py      # Configuration loader
│   ├── data/          # Data loading (MovieLens, synthetic)
│   ├── models/        # Two-Tower (towers.py) and rankers
│   ├── training/      # Trainer, dataset, utils
│   ├── features/      # Feature store and engineering
│   ├── serving/       # Retrieval engine, recommendation service
│   ├── streaming/     # Kafka consumer
│   ├── evaluation/    # Metrics (Recall, NDCG, Hit Rate, MRR, MAP)
│   └── api/           # FastAPI app, schemas, routes
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Setup

1. Clone the repo.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   make install
   ```
4. Copy `.env.example` to `.env` and adjust if needed.

## Training

- `make train` — Train on synthetic data (quick test).
- `make train-movielens` — Download MovieLens-1M and train.

## Running the API

- `make serve` — Dev mode with reload.
- `make serve-prod` — Production mode with 4 workers.
- API docs: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /recommend | Get recommendations |
| POST | /feedback | Submit user feedback |
| GET | /health | Health check |
| GET | /metrics | Prometheus metrics |
| POST | /models/reload | Reload models |

## Docker Deployment

- `make docker-build` — Build the Docker image.
- `make docker-up` — Start Redis, Kafka, MLflow, Prometheus, Grafana, API.
- `make docker-down` — Stop all services.

## Testing

- `make test` — Run tests.
- Tests cover model architecture, data loading, and evaluation metrics.

## Evaluation Metrics

The system evaluates on:

- Recall@K
- NDCG@K
- Hit Rate@K
- MRR
- MAP
- Coverage
- Diversity
- Novelty
