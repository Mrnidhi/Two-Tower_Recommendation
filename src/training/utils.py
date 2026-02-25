"""Training utility functions."""

from typing import Any, Dict, Optional

import torch

from ..models.towers import UserTower, ItemTower, TwoTowerModel


def create_two_tower_model_for_training(
    user_feature_dim: int,
    item_feature_dim: int,
    config: Optional[Dict[str, Any]] = None,
) -> TwoTowerModel:
    """Create a TwoTowerModel configured for training with sensible defaults."""
    config = config or {}

    embedding_dim = config.get("embedding_dim", 64)
    hidden_layers = config.get("hidden_layers", [128, 64])
    dropout_rate = config.get("dropout_rate", 0.2)
    activation = config.get("activation", "relu")
    temperature = config.get("temperature", 0.1)

    user_tower = UserTower(
        input_dim=user_feature_dim, embedding_dim=embedding_dim,
        hidden_layers=hidden_layers, dropout_rate=dropout_rate, activation=activation,
    )
    item_tower = ItemTower(
        input_dim=item_feature_dim, embedding_dim=embedding_dim,
        hidden_layers=hidden_layers, dropout_rate=dropout_rate, activation=activation,
        use_content_embedding=False,
    )
    return TwoTowerModel(
        user_tower=user_tower, item_tower=item_tower,
        temperature=temperature, use_bias=config.get("use_bias", True),
    )


def get_device(prefer_gpu: bool = True) -> str:
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int = 42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
