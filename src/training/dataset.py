"""PyTorch Dataset for MovieLens data with negative sampling."""

from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..data.movielens import (
    create_user_features,
    create_movie_features,
    get_user_positive_items,
    sample_negative_items,
)


class MovieLensDataset(Dataset):
    """PyTorch Dataset for MovieLens interactions with negative sampling support."""

    def __init__(
        self,
        interactions: pd.DataFrame,
        users: pd.DataFrame,
        movies: pd.DataFrame,
        num_negatives: int = 4,
        is_training: bool = True,
    ):
        self.interactions = interactions.reset_index(drop=True)
        self.users = users
        self.movies = movies
        self.num_negatives = num_negatives
        self.is_training = is_training

        self.user_positive_items = get_user_positive_items(interactions)
        self.num_items = movies["movie_idx"].max() + 1

        self.user_features = self._precompute_user_features()
        self.movie_features = self._precompute_movie_features()

    def _precompute_user_features(self) -> np.ndarray:
        all_user_idx = np.arange(self.users["user_idx"].max() + 1)
        return create_user_features(self.users, all_user_idx, normalize=True)

    def _precompute_movie_features(self) -> np.ndarray:
        all_movie_idx = np.arange(self.movies["movie_idx"].max() + 1)
        return create_movie_features(self.movies, all_movie_idx, normalize=True)

    def __len__(self) -> int:
        return len(self.interactions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.interactions.iloc[idx]
        user_idx = int(row["user_idx"])
        pos_item_idx = int(row["movie_idx"])
        label = float(row["label"])

        user_feat = self.user_features[user_idx]
        pos_item_feat = self.movie_features[pos_item_idx]

        if self.is_training and self.num_negatives > 0:
            neg_item_indices = sample_negative_items(
                user_idx, self.user_positive_items, self.num_items, self.num_negatives
            )
            neg_item_feats = self.movie_features[neg_item_indices]
            return {
                "user_idx": user_idx,
                "user_features": torch.tensor(user_feat, dtype=torch.float32),
                "pos_item_idx": pos_item_idx,
                "pos_item_features": torch.tensor(pos_item_feat, dtype=torch.float32),
                "neg_item_indices": torch.tensor(neg_item_indices, dtype=torch.long),
                "neg_item_features": torch.tensor(neg_item_feats, dtype=torch.float32),
                "label": torch.tensor(label, dtype=torch.float32),
            }

        return {
            "user_idx": user_idx,
            "user_features": torch.tensor(user_feat, dtype=torch.float32),
            "pos_item_idx": pos_item_idx,
            "pos_item_features": torch.tensor(pos_item_feat, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.float32),
        }


def collate_fn(batch: list) -> Dict[str, torch.Tensor]:
    """Custom collate: stack feature/index tensors, convert scalars."""
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        if "features" in key or "indices" in key:
            collated[key] = torch.stack([b[key] for b in batch])
        else:
            collated[key] = torch.tensor([b[key] for b in batch])
    return collated
