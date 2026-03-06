"""Recommendation service business logic."""

import random
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import HTTPException
from loguru import logger
from prometheus_client import Counter, Histogram, REGISTRY

from ..config import get_config
from ..features import FeatureStore
from ..models import TwoTowerModel, create_ranking_model, create_two_tower_model
from .retrieval import RetrievalEngine


def _get_or_create_metric(cls, name, description, labels):
    try:
        return cls(name, description, labels)
    except ValueError:
        for collector in REGISTRY._collector_to_names:
            if name in REGISTRY._collector_to_names.get(collector, []):
                return collector
        return cls(name, description, labels)


recommendation_counter = _get_or_create_metric(
    Counter, "recommendations_total", "Total recommendations served",
    ["model_version", "status"],
)
recommendation_latency = _get_or_create_metric(
    Histogram, "recommendation_latency_seconds", "Recommendation latency",
    ["model_version", "stage"],
)


class RecommendationService:
    """Handles model loading, retrieval, ranking, and response building.

    Uses in-memory caching for demo. In production, use Redis.
    """

    def __init__(self):
        self.config = get_config()
        self.initialized = False
        self.feature_store = None
        self.two_tower_model = None
        self.ranking_model = None
        self.retrieval_engine = None
        self.item_metadata_cache: Dict[str, Dict] = {}
        self.user_embedding_cache: Dict[str, Dict] = {}
        self.cache_ttl = 300

    async def initialize(self):
        if self.initialized:
            return
        logger.info("Initializing recommendation service...")
        try:
            self.feature_store = FeatureStore(self.config.get("feature_store"))
            self._load_models()
            self.retrieval_engine = RetrievalEngine(self.config.get("retrieval"))
            await self._precompute_item_embeddings()
            self.initialized = True
            logger.info("Recommendation service initialized")
        except Exception as e:
            logger.error(f"Failed to initialize service: {e}")
            raise

    def _load_models(self):
        model_config = self.config.get("model.two_tower")
        self.two_tower_model = create_two_tower_model(model_config)
        self.two_tower_model.eval()

        checkpoint_path = "models/checkpoints/two_tower_latest.pth"
        try:
            self.two_tower_model.load_model(checkpoint_path)
            logger.info(f"Loaded Two-Tower model from {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Could not load Two-Tower model: {e}. Using random init.")

        if create_ranking_model is not None:
            ranking_config = self.config.get("model.ranking")
            model_type = ranking_config.get("model_type", "xgboost")
            self.ranking_model = create_ranking_model(model_type, ranking_config)
            try:
                self.ranking_model.load(f"models/checkpoints/{model_type}_ranker.pkl")
            except Exception:
                self.ranking_model = None

    async def _precompute_item_embeddings(self):
        num_items = 1000
        item_ids = [f"item_{i}" for i in range(num_items)]
        item_features = {
            "numerical": torch.randn(num_items, 10),
            "categorical": {},
            "content_embeddings": torch.randn(num_items, 768),
        }
        with torch.no_grad():
            item_embeddings = self.two_tower_model.get_item_embeddings(item_features)
        # Contiguous copy avoids memory issues with Faiss
        embeddings_np = np.ascontiguousarray(
            item_embeddings.detach().cpu().numpy(), dtype=np.float32
        )
        self.retrieval_engine.build_index(embeddings_np, item_ids)
        logger.info(f"Indexed {num_items} items")

    async def get_recommendations(self, request) -> dict:
        start_time = time.time()
        model_version = "primary"
        try:
            user_embedding = await self._get_user_embedding(request.user_id)

            with recommendation_latency.labels(model_version=model_version, stage="retrieval").time():
                candidates, scores, retrieval_metrics = self.retrieval_engine.retrieve(
                    user_embedding, k=request.num_recommendations * 10,
                )

            candidate_features = await self._get_candidate_features(
                request.user_id, candidates[0] if candidates else []
            )

            with recommendation_latency.labels(model_version=model_version, stage="ranking").time():
                if self.ranking_model and candidate_features is not None:
                    ranking_scores = self.ranking_model.predict(candidate_features)
                    ranked_indices = np.argsort(ranking_scores)[::-1]
                    final_candidates = [candidates[0][i] for i in ranked_indices[:request.num_recommendations]]
                    final_scores = [float(ranking_scores[i]) for i in ranked_indices[:request.num_recommendations]]
                else:
                    final_candidates = candidates[0][:request.num_recommendations]
                    final_scores = scores[0][:request.num_recommendations]

            recommendations = []
            for item_id, score in zip(final_candidates, final_scores):
                metadata = await self._get_item_metadata(item_id)
                recommendations.append({
                    "item_id": item_id, "score": score,
                    "title": metadata.get("title"), "category": metadata.get("category"),
                    "metadata": metadata,
                })

            recommendation_counter.labels(model_version=model_version, status="success").inc()
            return {
                "user_id": request.user_id,
                "recommendations": recommendations,
                "model_version": model_version,
                "response_time_ms": (time.time() - start_time) * 1000,
                "debug_info": {
                    "retrieval_latency_ms": retrieval_metrics.get("latency_ms"),
                    "num_candidates": len(candidates[0]) if candidates else 0,
                } if self.config.get("system.debug") else None,
            }
        except Exception as e:
            logger.error(f"Error getting recommendations: {e}")
            recommendation_counter.labels(model_version=model_version, status="error").inc()
            raise HTTPException(status_code=500, detail=str(e))

    async def _get_user_embedding(self, user_id: str) -> np.ndarray:
        if user_id in self.user_embedding_cache:
            entry = self.user_embedding_cache[user_id]
            if time.time() - entry["timestamp"] < self.cache_ttl:
                return entry["embedding"]

        try:
            user_features = self.feature_store.get_online_features(
                {"user": [user_id]},
                ["user_profile_features:*", "user_activity_features:*"],
            )
        except Exception:
            user_features = {"numerical": torch.randn(1, 10), "categorical": {}}

        with torch.no_grad():
            if isinstance(user_features, dict) and "numerical" in user_features:
                emb = self.two_tower_model.get_user_embeddings(user_features)
            else:
                emb = self.two_tower_model.get_user_embeddings(
                    {"numerical": torch.randn(1, 10), "categorical": {}}
                )

        embedding_np = emb.numpy()
        self.user_embedding_cache[user_id] = {"embedding": embedding_np, "timestamp": time.time()}
        return embedding_np

    async def _get_candidate_features(self, user_id: str, item_ids: List[str]) -> Optional[Any]:
        if not item_ids:
            return None
        try:
            import pandas as pd
            return pd.DataFrame({
                "user_item_clicks": np.random.randint(0, 10, len(item_ids)),
                "user_item_views": np.random.randint(0, 50, len(item_ids)),
                "item_popularity": np.random.uniform(0, 1, len(item_ids)),
                "item_freshness": np.random.uniform(0, 1, len(item_ids)),
                "user_category_affinity": np.random.uniform(0, 1, len(item_ids)),
            })
        except Exception:
            return None

    async def _get_item_metadata(self, item_id: str) -> Dict[str, Any]:
        if item_id in self.item_metadata_cache:
            return self.item_metadata_cache[item_id]
        metadata = {
            "title": f"Item {item_id}",
            "category": random.choice(["tech", "sports", "entertainment", "news"]),
            "publish_date": datetime.now().isoformat(),
            "author": f"Author {random.randint(1, 100)}",
        }
        self.item_metadata_cache[item_id] = metadata
        return metadata

    async def process_feedback(self, feedback) -> dict:
        logger.info(f"Feedback: {feedback.user_id} {feedback.event_type} {feedback.item_id}")
        return {"status": "success", "message": "Feedback recorded"}


def run_server():
    import uvicorn
    config = get_config()
    workers = config.get("serving.api.workers", 4)
    host = config.get("serving.api.host", "0.0.0.0")
    port = config.get("serving.api.port", 8000)

    if workers > 1:
        uvicorn.run("src.api:create_app", factory=True, host=host, port=port,
                     workers=workers, log_level="info")
    else:
        from src.api import create_app
        uvicorn.run(create_app(), host=host, port=port, log_level="info")
