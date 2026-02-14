"""Synthetic data generation for training and testing."""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from loguru import logger


def generate_synthetic_data(
    num_users: int = 1000,
    num_items: int = 5000,
    num_interactions: int = 50000,
    include_numerical_features: bool = True,
    num_numerical_features: int = 10,
    random_seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic user-item interaction data for training."""
    if random_seed is not None:
        np.random.seed(random_seed)
        random.seed(random_seed)

    logger.info(
        f"Generating synthetic data: {num_users} users, {num_items} items, "
        f"{num_interactions} interactions"
    )

    user_features = pd.DataFrame({
        "user_id": [f"user_{i}" for i in range(num_users)],
        "age": np.random.randint(18, 65, num_users),
        "gender": np.random.choice(["M", "F", "O"], num_users),
        "location": np.random.choice(["US", "UK", "CA", "AU"], num_users),
        "subscription_tier": np.random.choice(["free", "basic", "premium"], num_users),
        "income": np.random.normal(50000, 15000, num_users),
        "signup_days": np.random.randint(1, 365, num_users),
    })
    if include_numerical_features:
        for i in range(num_numerical_features):
            user_features[f"user_feat_{i}"] = np.random.randn(num_users)

    item_features = pd.DataFrame({
        "item_id": [f"item_{i}" for i in range(num_items)],
        "category": np.random.choice(
            ["tech", "sports", "entertainment", "news", "lifestyle",
             "electronics", "clothing", "books", "home"], num_items
        ),
        "quality_score": np.random.uniform(0.5, 1.0, num_items),
        "freshness_score": np.random.uniform(0.3, 1.0, num_items),
        "price": np.random.uniform(10, 500, num_items),
        "rating": np.random.uniform(3.0, 5.0, num_items),
        "popularity": np.random.exponential(1.0, num_items),
    })
    if include_numerical_features:
        for i in range(num_numerical_features):
            item_features[f"item_feat_{i}"] = np.random.randn(num_items)

    # Simulate preference patterns
    interactions = []
    for _ in range(num_interactions):
        user_idx = np.random.randint(num_users)
        item_idx = np.random.randint(num_items)
        user_age = user_features.iloc[user_idx]["age"]
        item_category = item_features.iloc[item_idx]["category"]

        if user_age < 30 and item_category in ["tech", "entertainment", "electronics"]:
            label = np.random.choice([0, 1], p=[0.2, 0.8])
            rating = random.uniform(4.0, 5.0)
        else:
            label = np.random.choice([0, 1], p=[0.7, 0.3])
            rating = random.uniform(3.0, 4.5)

        interactions.append({
            "user_id": f"user_{user_idx}", "item_id": f"item_{item_idx}",
            "label": label, "rating": rating, "timestamp": pd.Timestamp.now(),
        })

    return user_features, item_features, pd.DataFrame(interactions)


def create_tensors_from_features(
    user_features: pd.DataFrame,
    item_features: pd.DataFrame,
    target_dim: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert feature DataFrames to padded tensors for model training."""
    num_users = len(user_features)
    num_items = len(item_features)

    user_numerical_cols = ["age", "income", "signup_days"]
    user_numerical_cols += [c for c in user_features.columns if "user_feat_" in c]
    available_user_cols = [c for c in user_numerical_cols if c in user_features.columns]

    if not available_user_cols:
        user_numerical = torch.randn(num_users, target_dim)
    else:
        user_data = user_features[available_user_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        user_numerical = torch.tensor(user_data.values, dtype=torch.float32)

    if "income" in available_user_cols:
        idx = available_user_cols.index("income")
        user_numerical[:, idx] = user_numerical[:, idx] / 1000

    if user_numerical.shape[1] < target_dim:
        padding = target_dim - user_numerical.shape[1]
        user_numerical = torch.cat([user_numerical, torch.randn(num_users, padding)], dim=1)

    item_numerical_cols = ["price", "rating", "popularity", "quality_score", "freshness_score"]
    item_numerical_cols += [c for c in item_features.columns if "item_feat_" in c]
    available_item_cols = [c for c in item_numerical_cols if c in item_features.columns]

    if not available_item_cols:
        item_numerical = torch.randn(num_items, target_dim)
    else:
        item_data = item_features[available_item_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        item_numerical = torch.tensor(item_data.values, dtype=torch.float32)

    if "price" in available_item_cols:
        idx = available_item_cols.index("price")
        item_numerical[:, idx] = item_numerical[:, idx] / 100

    if item_numerical.shape[1] < target_dim:
        padding = target_dim - item_numerical.shape[1]
        item_numerical = torch.cat([item_numerical, torch.randn(num_items, padding)], dim=1)

    return user_numerical, item_numerical


def prepare_two_tower_data(
    user_features: pd.DataFrame,
    item_features: pd.DataFrame,
    interactions: pd.DataFrame,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare data for two-tower model training."""
    data = interactions.merge(user_features, on="user_id").merge(item_features, on="item_id")

    user_num_cols = [c for c in user_features.columns if "user_feat_" in c] or ["age"]
    item_num_cols = [c for c in item_features.columns if "item_feat_" in c] or ["quality_score"]

    user_numerical = torch.tensor(data[user_num_cols].values, dtype=torch.float32)
    item_numerical = torch.tensor(data[item_num_cols].values, dtype=torch.float32)
    labels = torch.tensor(data["label"].values, dtype=torch.float32)
    return user_numerical, item_numerical, labels
