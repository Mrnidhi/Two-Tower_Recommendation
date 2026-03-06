"""Retrieval layer for candidate generation using ANN search."""

import hashlib
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch  # must import before faiss to avoid segfault on some platforms
import numpy as np
import faiss
from loguru import logger
from annoy import AnnoyIndex as _AnnoyIndex


class IndexBase(ABC):

    @abstractmethod
    def build(self, embeddings: np.ndarray, ids: List[str]):
        pass

    @abstractmethod
    def search(self, query_embeddings: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def add(self, embeddings: np.ndarray, ids: List[str]):
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass


class FaissIndex(IndexBase):
    """Faiss-based ANN index."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.dimension = self.config.get("dimension", 128)
        self.index_factory = self.config.get("index_factory", "IVF1024,Flat")
        self.metric = self.config.get("metric", "cosine")
        self.nprobe = self.config.get("nprobe", 20)
        self.use_gpu = self.config.get("use_gpu", False)
        self.index = None
        self.id_map: Dict[int, str] = {}
        self.reverse_id_map: Dict[str, int] = {}
        self.current_size = 0

    def build(self, embeddings: np.ndarray, ids: List[str]):
        n_items = len(embeddings)
        logger.info(f"Building Faiss index for {n_items} items...")
        start_time = time.time()
        embeddings = embeddings.astype(np.float32)

        if self.metric == "cosine":
            faiss.normalize_L2(embeddings)

        # IVF requires enough data points for clustering
        index_factory = self.index_factory
        if "IVF" in index_factory and n_items < 1024:
            logger.info(f"Dataset too small ({n_items}) for IVF, falling back to Flat")
            index_factory = "Flat"

        if index_factory == "Flat":
            if self.metric == "cosine":
                self.index = faiss.IndexFlatIP(self.dimension)
            else:
                self.index = faiss.IndexFlatL2(self.dimension)
        else:
            self.index = faiss.index_factory(
                self.dimension, index_factory,
                faiss.METRIC_INNER_PRODUCT if self.metric == "cosine" else faiss.METRIC_L2,
            )

        if self.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        if not self.index.is_trained:
            self.index.train(embeddings)

        self.index.add(embeddings)

        for i, item_id in enumerate(ids):
            self.id_map[i] = item_id
            self.reverse_id_map[item_id] = i

        self.current_size = len(embeddings)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe

        logger.info(f"Index built in {time.time() - start_time:.2f}s")

    def search(
        self, query_embeddings: np.ndarray, k: int = 10,
        filter_ids: Optional[List[str]] = None,
    ) -> Tuple[List[List[str]], List[List[float]]]:
        if self.index is None:
            raise ValueError("Index not built yet")

        query_embeddings = query_embeddings.astype(np.float32)
        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.reshape(1, -1)

        if self.metric == "cosine":
            faiss.normalize_L2(query_embeddings)

        k_search = min(k * 2, self.current_size) if filter_ids else k
        distances, indices = self.index.search(query_embeddings, k_search)

        batch_ids, batch_distances = [], []
        for i in range(len(query_embeddings)):
            item_ids, item_distances = [], []
            for j in range(k_search):
                idx = indices[i, j]
                if idx >= 0 and idx in self.id_map:
                    item_id = self.id_map[idx]
                    if filter_ids is None or item_id in filter_ids:
                        item_ids.append(item_id)
                        item_distances.append(float(distances[i, j]))
                        if len(item_ids) >= k:
                            break
            batch_ids.append(item_ids)
            batch_distances.append(item_distances)
        return batch_ids, batch_distances

    def add(self, embeddings: np.ndarray, ids: List[str]):
        if self.index is None:
            raise ValueError("Index not built yet")
        embeddings = embeddings.astype(np.float32)
        if self.metric == "cosine":
            faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        for i, item_id in enumerate(ids):
            new_idx = self.current_size + i
            self.id_map[new_idx] = item_id
            self.reverse_id_map[item_id] = new_idx
        self.current_size += len(embeddings)

    def save(self, path: str):
        if self.index is None:
            raise ValueError("No index to save")
        import pickle
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p.with_suffix(".faiss")))
        with open(p.with_suffix(".pkl"), "wb") as f:
            pickle.dump({
                "id_map": self.id_map, "reverse_id_map": self.reverse_id_map,
                "current_size": self.current_size, "config": self.config,
            }, f)

    def load(self, path: str):
        import pickle
        p = Path(path)
        self.index = faiss.read_index(str(p.with_suffix(".faiss")))
        with open(p.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
            self.id_map = data["id_map"]
            self.reverse_id_map = data["reverse_id_map"]
            self.current_size = data["current_size"]
            self.config = data["config"]
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe
        logger.info(f"Loaded index from {path} with {self.current_size} items")


class AnnoyRetriever(IndexBase):
    """Annoy-based ANN index (alternative to Faiss)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.dimension = self.config.get("dimension", 128)
        self.n_trees = self.config.get("n_trees", 10)
        self.metric = self.config.get("metric", "angular")
        self.index = None
        self.id_map: Dict[int, str] = {}
        self.reverse_id_map: Dict[str, int] = {}
        self.current_size = 0

    def build(self, embeddings: np.ndarray, ids: List[str]):
        logger.info(f"Building Annoy index for {len(embeddings)} items...")
        start_time = time.time()

        self.index = _AnnoyIndex(self.dimension, self.metric)
        for i, (embedding, item_id) in enumerate(zip(embeddings, ids)):
            self.index.add_item(i, embedding)
            self.id_map[i] = item_id
            self.reverse_id_map[item_id] = i

        self.index.build(self.n_trees)
        self.current_size = len(embeddings)
        logger.info(f"Annoy index built in {time.time() - start_time:.2f}s")

    def search(self, query_embeddings: np.ndarray, k: int = 10,
               filter_ids=None) -> Tuple[List[List[str]], List[List[float]]]:
        if self.index is None:
            raise ValueError("Index not built yet")
        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.reshape(1, -1)

        batch_ids, batch_distances = [], []
        for query in query_embeddings:
            indices, distances = self.index.get_nns_by_vector(query, k, include_distances=True)
            batch_ids.append([self.id_map[idx] for idx in indices])
            batch_distances.append(distances)
        return batch_ids, batch_distances

    def add(self, embeddings: np.ndarray, ids: List[str]):
        logger.warning("Annoy doesn't support incremental updates. Rebuild required.")

    def save(self, path: str):
        if self.index is None:
            raise ValueError("No index to save")
        import pickle
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.index.save(str(p.with_suffix(".ann")))
        with open(p.with_suffix(".pkl"), "wb") as f:
            pickle.dump({
                "id_map": self.id_map, "reverse_id_map": self.reverse_id_map,
                "current_size": self.current_size, "config": self.config,
            }, f)

    def load(self, path: str):
        import pickle
        p = Path(path)
        with open(p.with_suffix(".pkl"), "rb") as f:
            data = pickle.load(f)
            self.id_map = data["id_map"]
            self.reverse_id_map = data["reverse_id_map"]
            self.current_size = data["current_size"]
            self.config = data["config"]
        self.dimension = self.config.get("dimension", 128)
        self.index = _AnnoyIndex(self.dimension, self.metric)
        self.index.load(str(p.with_suffix(".ann")))


class RetrievalEngine:
    """High-level retrieval engine managing indices and caching."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.index_type = config.get("index_type", "faiss")
        self.top_k = config.get("top_k", 100)
        self.index = self._create_index()
        self.cache: Dict[str, Any] = {}
        self.cache_ttl = config.get("cache_ttl", 300)
        self.last_cache_clear = time.time()
        self.total_queries = 0
        self.cache_hits = 0
        self.total_latency = 0.0

    def _create_index(self) -> IndexBase:
        index_config = self.config.get(self.index_type, {})
        index_config["dimension"] = self.config.get("embedding_dim", 128)
        if self.index_type == "faiss":
            return FaissIndex(index_config)
        elif self.index_type == "annoy":
            return AnnoyRetriever(index_config)
        raise ValueError(f"Unknown index type: {self.index_type}")

    def build_index(self, embeddings: np.ndarray, ids: List[str]):
        self.index.build(embeddings, ids)
        self.cache.clear()

    def retrieve(
        self, query_embeddings: np.ndarray, k: Optional[int] = None,
        filter_ids: Optional[List[str]] = None, use_cache: bool = True,
    ) -> Tuple[List[List[str]], List[List[float]], Dict[str, Any]]:
        start_time = time.time()
        k = k or self.top_k

        cache_key = None
        if use_cache and filter_ids is None:
            cache_key = hashlib.md5(query_embeddings.tobytes()).hexdigest()
            if cache_key in self.cache:
                entry = self.cache[cache_key]
                if time.time() - entry["timestamp"] < self.cache_ttl:
                    self.cache_hits += 1
                    self.total_queries += 1
                    latency = time.time() - start_time
                    self.total_latency += latency
                    return entry["ids"], entry["scores"], {"latency_ms": latency * 1000, "cache_hit": True}

        item_ids, scores = self.index.search(query_embeddings, k, filter_ids)

        if use_cache and cache_key:
            self.cache[cache_key] = {"ids": item_ids, "scores": scores, "timestamp": time.time()}
            if time.time() - self.last_cache_clear > self.cache_ttl:
                self._clear_expired_cache()

        latency = time.time() - start_time
        self.total_queries += 1
        self.total_latency += latency

        return item_ids, scores, {
            "latency_ms": latency * 1000, "cache_hit": False,
            "num_results": sum(len(ids) for ids in item_ids),
        }

    def update_index(self, new_embeddings: np.ndarray, new_ids: List[str]):
        self.index.add(new_embeddings, new_ids)
        self.cache.clear()

    def _clear_expired_cache(self):
        now = time.time()
        expired = [k for k, v in self.cache.items() if now - v["timestamp"] > self.cache_ttl]
        for k in expired:
            del self.cache[k]
        self.last_cache_clear = now

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "avg_latency_ms": self.total_latency / max(self.total_queries, 1) * 1000,
            "cache_hit_rate": self.cache_hits / max(self.total_queries, 1),
            "cache_size": len(self.cache),
            "index_size": self.index.current_size,
            "index_type": self.index_type,
        }

    def save(self, path: str):
        self.index.save(path)

    def load(self, path: str):
        self.index.load(path)
        self.cache.clear()
