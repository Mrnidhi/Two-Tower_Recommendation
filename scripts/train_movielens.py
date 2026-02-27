#!/usr/bin/env python3
"""Train Two-Tower model on MovieLens-1M dataset."""

import argparse
import pickle
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.movielens import MovieLensLoader
from src.training import (
    TwoTowerTrainer, MovieLensDataset, collate_fn,
    create_two_tower_model_for_training,
)


def main():
    parser = argparse.ArgumentParser(description="Train Two-Tower on MovieLens-1M")
    parser.add_argument("--data-path", type=str, default="ml-1m")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-negatives", type=int, default=16)
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add("logs/training.log", rotation="10 MB", level="DEBUG")

    logger.info("=" * 60)
    logger.info("Two-Tower Model Training on MovieLens-1M")
    logger.info("=" * 60)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    logger.info(f"Device: {device}")

    loader = MovieLensLoader(args.data_path)
    data = loader.load_and_preprocess(
        split_method="time", val_ratio=0.1, test_ratio=0.1,
        implicit_threshold=4.0, min_user_interactions=5, min_item_interactions=5,
    )
    logger.info(f"Users: {data.num_users:,} | Movies: {data.num_movies:,} | Interactions: {data.num_interactions:,}")

    train_dataset = MovieLensDataset(
        data.train_interactions, data.users, data.movies,
        num_negatives=args.num_negatives, is_training=True,
    )
    val_dataset = MovieLensDataset(
        data.val_interactions, data.users, data.movies,
        num_negatives=0, is_training=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True, collate_fn=collate_fn,
    )

    user_feature_dim = train_dataset.user_features.shape[1]
    movie_feature_dim = train_dataset.movie_features.shape[1]

    model = create_two_tower_model_for_training(
        user_feature_dim, movie_feature_dim,
        {"embedding_dim": args.embedding_dim, "hidden_layers": [256, 128],
         "dropout_rate": 0.2, "temperature": 0.05},
    )

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")

    trainer = TwoTowerTrainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        config={"learning_rate": args.lr, "weight_decay": 1e-5,
                "early_stopping_patience": 5, "checkpoint_dir": "models/checkpoints"},
        device=device,
    )
    trainer.train(args.epochs)

    metadata = {
        "user_encoder": data.user_encoder, "movie_encoder": data.movie_encoder,
        "num_users": data.num_users, "num_movies": data.num_movies,
        "user_feature_dim": user_feature_dim, "movie_feature_dim": movie_feature_dim,
    }
    with open("models/checkpoints/data_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    data.test_interactions.to_parquet("data/processed/test_interactions.parquet")
    data.users.to_parquet("data/processed/users.parquet")
    data.movies.to_parquet("data/processed/movies.parquet")

    logger.info("Training completed!")


if __name__ == "__main__":
    main()
