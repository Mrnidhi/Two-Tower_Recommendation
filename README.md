# Real-Time Two-Tower Recommendation System

A production-style recommendation system built in PyTorch. It learns separate embeddings for users and items, finds the closest matches using approximate nearest neighbor search, then re-ranks them with a gradient-boosted model -- all served through a FastAPI endpoint with real-time feature updates via Kafka.

## How It Works

The system has three stages: **retrieval**, **ranking**, and **serving**.

### Retrieval (Two-Tower Model)

Two neural networks (towers) run independently -- one encodes user features into a vector, the other encodes item features into a vector of the same size. During training, the model learns to place users and items that interact positively close together in embedding space using contrastive loss (in-batch negatives + explicit negatives).

At serving time, all item embeddings are precomputed and indexed in a Faiss (or Annoy) index. When a request comes in, only the user tower runs -- it produces an embedding, and Faiss finds the nearest item embeddings in milliseconds. This retrieves ~100 candidates from potentially millions of items.

### Ranking

The retrieved candidates are re-ranked by a second-stage model (XGBoost, LightGBM, or DeepFM) that considers richer features like click history, item freshness, and user-item interaction patterns. This produces the final ordered list.

### Real-Time Updates

A Kafka consumer listens for user events (clicks, views) and updates streaming features in near real-time. Item embedding updates are pushed directly to the Faiss index without rebuilding.

```
                          ┌─────────────┐
                          │  User Tower  │──── user embedding ────┐
                          └─────────────┘                         │
                                                                  ▼
User Request ──▶ FastAPI ──▶ Feature Store ──▶              Faiss ANN Search
                                                                  │
                          ┌─────────────┐                    top-100 candidates
                          │  Item Tower  │──── item embeddings    │
                          └─────────────┘    (precomputed)        ▼
                                                            XGBoost Ranker
                                                                  │
Kafka Events ──▶ Stream Processor ──▶ Feature Store          top-K results
                                          │                       │
                                          └── real-time ──────▶ Response
                                              features
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Embedding model | PyTorch | User and item towers with contrastive loss |
| Retrieval | Faiss / Annoy | Approximate nearest neighbor search |
| Ranking | XGBoost / LightGBM / DeepFM | Second-stage candidate re-ranking |
| API | FastAPI | Serving recommendations with <100ms latency |
| Streaming | Kafka | Real-time user event processing |
| Caching | Redis | User embedding and feature caching |
| Monitoring | Prometheus + Grafana | Latency, throughput, cache hit rates |
| Experiment tracking | MLflow | Model versioning and metric logging |
| Orchestration | Docker Compose | Full stack deployment |

## Project Structure

```
├── configs/
│   ├── config.yaml           # Model, retrieval, serving, streaming config
│   ├── nginx.conf            # Reverse proxy
│   └── prometheus.yml        # Scrape targets
├── scripts/
│   ├── train.py              # Train on synthetic data (quick test)
│   ├── train_movielens.py    # Train on MovieLens-1M
│   └── evaluate.py           # Compute Recall, NDCG, MRR, etc.
├── src/
│   ├── config.py             # YAML config loader with env overrides
│   ├── data/
│   │   ├── movielens.py      # MovieLens-1M loader, splits, feature creation
│   │   └── synthetic.py      # Synthetic data for development
│   ├── models/
│   │   ├── towers.py         # UserTower, ItemTower, TwoTowerModel
│   │   └── rankers.py        # XGBoost, LightGBM, DeepFM rankers
│   ├── training/
│   │   ├── trainer.py        # Training loop, early stopping, checkpointing
│   │   ├── dataset.py        # PyTorch Dataset with negative sampling
│   │   └── utils.py          # Model factory, device selection, seeding
│   ├── features/
│   │   ├── store.py          # In-memory feature store (swap for Redis/Feast)
│   │   └── engineering.py    # Windowed aggregations, encoding, scaling
│   ├── serving/
│   │   ├── retrieval.py      # Faiss/Annoy index, RetrievalEngine with caching
│   │   └── service.py        # Full pipeline: embed → retrieve → rank → respond
│   ├── streaming/
│   │   └── consumer.py       # Kafka consumer, event handlers
│   ├── evaluation/
│   │   └── metrics.py        # Recall, NDCG, MRR, MAP, diversity, novelty
│   └── api/
│       ├── app.py            # FastAPI app factory
│       ├── schemas.py        # Request/response Pydantic models
│       └── routes/           # Health, recommendation, management endpoints
├── tests/
│   ├── test_models.py        # Tower architecture, loss, save/load
│   ├── test_data.py          # Data loading, splits, feature creation
│   └── test_evaluation.py    # Metric correctness
├── Dockerfile                # Multi-stage build
├── docker-compose.yml        # Full stack (10 services)
├── Makefile
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/Mrnidhi/Two-Tower_Recommendation.git
cd Two-Tower_Recommendation
python -m venv venv
source venv/bin/activate
make install
cp .env.example .env
```

## Training

**Quick test with synthetic data:**

```bash
make train
```

Generates random users/items, trains the two-tower model for 10 epochs, saves checkpoint to `models/checkpoints/`.

**Train on MovieLens-1M (recommended):**

```bash
make train-movielens
```

Downloads the [MovieLens-1M dataset](https://grouplens.org/datasets/movielens/1m/) (~1M ratings, 6K users, 4K movies), converts ratings to implicit feedback (rating >= 4 is positive), applies k-core filtering, trains for 20 epochs with early stopping.

The trainer uses:
- Mixed loss: 70% explicit contrastive + 30% in-batch negatives
- Adam optimizer with weight decay
- Learning rate scheduling (ReduceLROnPlateau)
- Gradient clipping at norm 1.0
- Best model saved to `models/checkpoints/two_tower_best.pth`

**Evaluate:**

```bash
make evaluate
```

Runs the trained model against the held-out test set, computing Recall@K, NDCG@K, Hit Rate@K, MRR, MAP, coverage, diversity, and novelty.

## Running the API

```bash
make serve            # Dev mode (auto-reload)
make serve-prod       # Production (4 workers)
```

API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/recommend` | Get personalized recommendations for a user |
| `POST` | `/feedback` | Record a user event (click, view, like) |
| `GET` | `/health` | Service health and initialization status |
| `GET` | `/metrics` | Prometheus-format metrics |
| `POST` | `/models/reload` | Hot-reload model weights without restart |
| `POST` | `/features/materialize` | Trigger feature materialization |

**Example request:**

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_42", "num_recommendations": 10}'
```

## Docker Deployment

The full stack runs 10 services:

```bash
make docker-build     # Build the API image
make docker-up        # Start everything
make docker-down      # Tear down
```

| Service | Port | Purpose |
|---------|------|---------|
| recsys-api | 8000 | Recommendation API |
| stream-processor | -- | Kafka event consumer |
| nginx | 80 | Reverse proxy |
| redis | 6379 | Caching and feature store |
| kafka | 9092 | Event streaming |
| kafka-ui | 8080 | Kafka topic browser |
| zookeeper | 2181 | Kafka coordination |
| mlflow | 5001 | Experiment tracking UI |
| prometheus | 9090 | Metrics collection |
| grafana | 3000 | Dashboards (admin/admin) |

## Testing

```bash
make test
```

Tests cover:
- Model architecture (output shapes, normalization, gradient flow, save/load roundtrip)
- Data pipeline (MovieLens loading, time splits, implicit feedback, feature creation, negative sampling)
- Evaluation metrics (Recall, NDCG, Precision, Hit Rate, MRR, MAP correctness against known values)

## Configuration

All settings live in `configs/config.yaml`. Key sections:

- **model.two_tower** -- embedding dim, hidden layers, dropout, temperature
- **model.ranking** -- ranker type and hyperparameters
- **retrieval** -- index type (faiss/annoy), top-k, nprobe
- **streaming.kafka** -- bootstrap servers, topics, consumer group
- **serving** -- host, port, workers, cache TTL

Environment variables override config values (see `.env.example`).
