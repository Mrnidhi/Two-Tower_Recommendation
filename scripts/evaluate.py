#!/usr/bin/env python3
"""Evaluate Two-Tower model on MovieLens-1M test set."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.movielens import (
    MovieLensLoader, create_user_features, create_movie_features, get_user_positive_items,
)
from src.models.towers import UserTower, ItemTower, TwoTowerModel
from src.evaluation.metrics import Evaluator, compute_diversity, compute_novelty


def load_model(checkpoint_path: str, user_dim: int, item_dim: int, device: str) -> TwoTowerModel:
    checkpoint = torch.load(checkpoint_path, map_location=device)

    user_state = checkpoint["user_tower_state"]
    first_hidden = user_state["mlp.0.weight"].shape[0]
    second_hidden = user_state["mlp.4.weight"].shape[0]
    embedding_dim = user_state["mlp.8.weight"].shape[0]

    user_tower = UserTower(input_dim=user_dim, embedding_dim=embedding_dim,
                           hidden_layers=[first_hidden, second_hidden])
    item_tower = ItemTower(input_dim=item_dim, embedding_dim=embedding_dim,
                           hidden_layers=[first_hidden, second_hidden],
                           use_content_embedding=False)
    model = TwoTowerModel(user_tower=user_tower, item_tower=item_tower,
                          temperature=checkpoint.get("temperature", 0.1))

    model.user_tower.load_state_dict(checkpoint["user_tower_state"])
    model.item_tower.load_state_dict(checkpoint["item_tower_state"])
    model.to(device).eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Evaluate Two-Tower model")
    parser.add_argument("--checkpoint", default="models/checkpoints/two_tower_best.pth")
    parser.add_argument("--data-path", default="ml-1m")
    parser.add_argument("--output", default="results/evaluation_results.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--k-values", default="5,10,20,50,100")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    k_values = [int(k) for k in args.k_values.split(",")]

    loader = MovieLensLoader(args.data_path)
    data = loader.load_and_preprocess(split_method="time")

    train_items = get_user_positive_items(data.train_interactions)
    test_ground_truth = {}
    for user_idx, group in data.test_interactions.groupby("user_idx"):
        positives = group[group["label"] == 1]["movie_idx"].tolist()
        if positives:
            test_ground_truth[user_idx] = set(positives)

    max_user_idx = max(data.users["user_idx"].max(), data.train_interactions["user_idx"].max())
    max_movie_idx = max(data.movies["movie_idx"].max(), data.train_interactions["movie_idx"].max())
    user_features = create_user_features(data.users, np.arange(max_user_idx + 1))
    movie_features = create_movie_features(data.movies, np.arange(max_movie_idx + 1))

    model = load_model(args.checkpoint, user_features.shape[1], movie_features.shape[1], device)

    with torch.no_grad():
        item_embeddings = model.get_item_embeddings({
            "numerical": torch.tensor(movie_features, dtype=torch.float32).to(device),
            "categorical": {},
        }).cpu().numpy()

    test_users = list(test_ground_truth.keys())
    recommendations: Dict[int, list] = {}

    for i in range(0, len(test_users), args.batch_size):
        batch_users = test_users[i : i + args.batch_size]
        with torch.no_grad():
            user_emb = model.get_user_embeddings({
                "numerical": torch.tensor(user_features[batch_users], dtype=torch.float32).to(device),
                "categorical": {},
            }).cpu().numpy()

        scores = np.dot(user_emb, item_embeddings.T)
        for j, user_idx in enumerate(batch_users):
            user_scores = scores[j].copy()
            if user_idx in train_items:
                for ti in train_items[user_idx]:
                    if ti < len(user_scores):
                        user_scores[ti] = -np.inf
            recommendations[user_idx] = np.argsort(user_scores)[::-1][:max(k_values)].tolist()

    evaluator = Evaluator(k_values=k_values, num_items=movie_features.shape[0])
    metrics = evaluator.evaluate(recommendations, test_ground_truth, train_items)
    print("\n" + str(metrics))

    diversity = compute_diversity(recommendations, item_embeddings, k=10)
    item_popularity = data.train_interactions["movie_idx"].value_counts().to_dict()
    novelty = compute_novelty(recommendations, item_popularity, k=10)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results = metrics.to_dict()
    results.update({"diversity@10": float(diversity), "novelty@10": float(novelty),
                     "num_test_users": len(test_users), "checkpoint": args.checkpoint})
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
