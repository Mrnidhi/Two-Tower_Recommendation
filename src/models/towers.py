"""Two-Tower model architecture for recommendation."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


class UserTower(nn.Module):
    """Encodes user features into a fixed-size embedding."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        hidden_layers: List[int] = [512, 256, 128],
        dropout_rate: float = 0.2,
        activation: str = "relu",
        categorical_features: Optional[Dict[str, int]] = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.categorical_features = categorical_features or {}

        self.embeddings = nn.ModuleDict()
        total_embedding_dim = 0
        for feat_name, cardinality in self.categorical_features.items():
            # Rule of thumb: embedding size ~ sqrt(cardinality), capped at 50
            embed_dim = min(50, (cardinality + 1) // 2)
            self.embeddings[feat_name] = nn.Embedding(
                cardinality + 1, embed_dim, padding_idx=0
            )
            total_embedding_dim += embed_dim

        total_input_dim = input_dim + total_embedding_dim

        layers = []
        prev_dim = total_input_dim
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, embedding_dim))

        self.mlp = nn.Sequential(*layers)
        self._init_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        return {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1),
            "tanh": nn.Tanh(),
        }.get(activation, nn.ReLU())

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.01)

    def forward(
        self,
        numerical_features: torch.Tensor,
        categorical_features: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        embedded_features = []
        if categorical_features:
            for feat_name, feat_tensor in categorical_features.items():
                if feat_name in self.embeddings:
                    embedded_features.append(self.embeddings[feat_name](feat_tensor))

        if embedded_features:
            features = torch.cat(
                [numerical_features, torch.cat(embedded_features, dim=-1)], dim=-1
            )
        else:
            features = numerical_features

        return F.normalize(self.mlp(features), p=2, dim=-1)


class ItemTower(nn.Module):
    """Encodes item features into a fixed-size embedding."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        hidden_layers: List[int] = [512, 256, 128],
        dropout_rate: float = 0.2,
        activation: str = "relu",
        categorical_features: Optional[Dict[str, int]] = None,
        use_content_embedding: bool = True,
        content_embedding_dim: int = 768,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.categorical_features = categorical_features or {}
        self.use_content_embedding = use_content_embedding

        self.embeddings = nn.ModuleDict()
        total_embedding_dim = 0
        for feat_name, cardinality in self.categorical_features.items():
            embed_dim = min(50, (cardinality + 1) // 2)
            self.embeddings[feat_name] = nn.Embedding(
                cardinality + 1, embed_dim, padding_idx=0
            )
            total_embedding_dim += embed_dim

        if use_content_embedding:
            self.content_projection = nn.Sequential(
                nn.Linear(content_embedding_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
            )
            total_embedding_dim += 128

        total_input_dim = input_dim + total_embedding_dim

        layers = []
        prev_dim = total_input_dim
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, embedding_dim))

        self.mlp = nn.Sequential(*layers)
        self._init_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        return {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1),
            "tanh": nn.Tanh(),
        }.get(activation, nn.ReLU())

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.01)

    def forward(
        self,
        numerical_features: torch.Tensor,
        categorical_features: Optional[Dict[str, torch.Tensor]] = None,
        content_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        embedded_features = []
        if categorical_features:
            for feat_name, feat_tensor in categorical_features.items():
                if feat_name in self.embeddings:
                    embedded_features.append(self.embeddings[feat_name](feat_tensor))

        if content_embeddings is not None and self.use_content_embedding:
            embedded_features.append(self.content_projection(content_embeddings))

        if embedded_features:
            features = torch.cat(
                [numerical_features, torch.cat(embedded_features, dim=-1)], dim=-1
            )
        else:
            features = numerical_features

        return F.normalize(self.mlp(features), p=2, dim=-1)


class TwoTowerModel(nn.Module):
    """Two-Tower model combining user and item towers for recommendation.

    Uses contrastive loss with temperature-scaled cosine similarity.
    """

    def __init__(
        self,
        user_tower: UserTower,
        item_tower: ItemTower,
        temperature: float = 0.05,
        use_bias: bool = True,
    ):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower
        # Low temperature sharpens the similarity distribution, making the model
        # more confident about positive/negative separation during training
        self.temperature = temperature

        if use_bias:
            self.user_bias = nn.Parameter(torch.zeros(1))
            self.item_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("user_bias", None)
            self.register_parameter("item_bias", None)

    def forward(
        self,
        user_features: Dict[str, torch.Tensor],
        item_features: Dict[str, torch.Tensor],
        compute_loss: bool = False,
        negative_items: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        user_embedding = self.user_tower(
            user_features.get("numerical", torch.empty(0)),
            user_features.get("categorical", {}),
        )
        item_embedding = self.item_tower(
            item_features.get("numerical", torch.empty(0)),
            item_features.get("categorical", {}),
            item_features.get("content_embeddings", None),
        )

        outputs = {
            "user_embedding": user_embedding,
            "item_embedding": item_embedding,
            "similarity": self.compute_similarity(user_embedding, item_embedding),
        }

        if compute_loss:
            if negative_items is not None:
                neg_item_embedding = self.item_tower(
                    negative_items.get("numerical", torch.empty(0)),
                    negative_items.get("categorical", {}),
                    negative_items.get("content_embeddings", None),
                )
                outputs["loss"] = self.contrastive_loss(
                    user_embedding, item_embedding, neg_item_embedding
                )
            else:
                outputs["loss"] = self.in_batch_negative_loss(
                    user_embedding, item_embedding
                )

        return outputs

    def compute_similarity(
        self, user_embedding: torch.Tensor, item_embedding: torch.Tensor
    ) -> torch.Tensor:
        # Embeddings are already L2-normalized, so dot product == cosine similarity
        similarity = torch.sum(user_embedding * item_embedding, dim=-1)
        similarity = similarity / self.temperature
        if self.user_bias is not None:
            similarity = similarity + self.user_bias + self.item_bias
        return similarity

    def contrastive_loss(
        self,
        user_embedding: torch.Tensor,
        pos_item_embedding: torch.Tensor,
        neg_item_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = user_embedding.shape[0]
        pos_sim = self.compute_similarity(user_embedding, pos_item_embedding)

        if neg_item_embedding.shape[0] > batch_size:
            neg_ratio = neg_item_embedding.shape[0] // batch_size
            neg_item_embedding = neg_item_embedding.view(batch_size, neg_ratio, -1)
            user_embedding_exp = user_embedding.unsqueeze(1).expand(-1, neg_ratio, -1)
            neg_sim = torch.sum(user_embedding_exp * neg_item_embedding, dim=-1)
            neg_sim = neg_sim / self.temperature
        else:
            neg_sim = self.compute_similarity(user_embedding, neg_item_embedding)

        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

    def in_batch_negative_loss(
        self, user_embedding: torch.Tensor, item_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Use every other item in the batch as a negative sample."""
        batch_size = user_embedding.shape[0]
        similarity_matrix = torch.matmul(user_embedding, item_embedding.t())
        similarity_matrix = similarity_matrix / self.temperature
        labels = torch.arange(batch_size, device=similarity_matrix.device)
        return F.cross_entropy(similarity_matrix, labels)

    def get_user_embeddings(self, user_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.user_tower(
            user_features.get("numerical", torch.empty(0)),
            user_features.get("categorical", {}),
        )

    def get_item_embeddings(self, item_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.item_tower(
            item_features.get("numerical", torch.empty(0)),
            item_features.get("categorical", {}),
            item_features.get("content_embeddings", None),
        )

    def save_model(self, path: str):
        torch.save(
            {
                "user_tower_state": self.user_tower.state_dict(),
                "item_tower_state": self.item_tower.state_dict(),
                "temperature": self.temperature,
                "user_bias": self.user_bias,
                "item_bias": self.item_bias,
            },
            path,
        )
        logger.info(f"Saved model checkpoint to {path}")

    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location="cpu")
        self.user_tower.load_state_dict(checkpoint["user_tower_state"])
        self.item_tower.load_state_dict(checkpoint["item_tower_state"])
        self.temperature = checkpoint["temperature"]
        if checkpoint.get("user_bias") is not None:
            self.user_bias = checkpoint["user_bias"]
            self.item_bias = checkpoint["item_bias"]
        logger.info(f"Loaded model checkpoint from {path}")


def create_two_tower_model(config: Dict[str, Any]) -> TwoTowerModel:
    """Factory: build a TwoTowerModel from a config dict."""
    user_config = config.get("user_tower", {})
    item_config = config.get("item_tower", {})

    user_tower = UserTower(
        input_dim=user_config.get("input_dim", 50),
        embedding_dim=config.get("embedding_dim", 128),
        hidden_layers=user_config.get("hidden_layers", [512, 256, 128]),
        dropout_rate=user_config.get("dropout_rate", 0.2),
        activation=user_config.get("activation", "relu"),
        categorical_features=user_config.get("categorical_features", {}),
    )

    item_tower = ItemTower(
        input_dim=item_config.get("input_dim", 50),
        embedding_dim=config.get("embedding_dim", 128),
        hidden_layers=item_config.get("hidden_layers", [512, 256, 128]),
        dropout_rate=item_config.get("dropout_rate", 0.2),
        activation=item_config.get("activation", "relu"),
        categorical_features=item_config.get("categorical_features", {}),
        use_content_embedding=item_config.get("use_content_embedding", True),
    )

    return TwoTowerModel(
        user_tower=user_tower,
        item_tower=item_tower,
        temperature=config.get("temperature", 0.05),
        use_bias=config.get("use_bias", True),
    )
