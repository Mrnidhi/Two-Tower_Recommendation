"""Train recommendation models (Two-Tower + optional ranking)."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from loguru import logger

from src.config import get_config
from src.data import generate_synthetic_data, prepare_two_tower_data
from src.models import create_two_tower_model, create_ranking_model


def train_two_tower_model(config):
    logger.info("Training Two-Tower model...")

    user_features, item_features, interactions = generate_synthetic_data()
    user_numerical, item_numerical, labels = prepare_two_tower_data(
        user_features, item_features, interactions
    )

    train_idx, val_idx = train_test_split(range(len(labels)), test_size=0.2, random_state=42)

    model = create_two_tower_model(config.get("model.two_tower", {}))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    num_epochs = 10
    batch_size = 256

    for epoch in range(num_epochs):
        model.train()
        epoch_loss, num_batches = 0, 0

        for i in range(0, len(train_idx), batch_size):
            batch_idx = train_idx[i : i + batch_size]
            outputs = model(
                {"numerical": user_numerical[batch_idx]},
                {"numerical": item_numerical[batch_idx]},
                compute_loss=False,
            )
            loss = criterion(outputs["similarity"], labels[batch_idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1

        model.eval()
        with torch.no_grad():
            val_out = model(
                {"numerical": user_numerical[val_idx]},
                {"numerical": item_numerical[val_idx]},
                compute_loss=False,
            )
            val_loss = criterion(val_out["similarity"], labels[val_idx])
            accuracy = ((torch.sigmoid(val_out["similarity"]) > 0.5).float() == labels[val_idx]).float().mean()

        logger.info(
            f"Epoch {epoch + 1}/{num_epochs} - "
            f"Train Loss: {epoch_loss / num_batches:.4f}, "
            f"Val Loss: {val_loss:.4f}, Val Acc: {accuracy:.4f}"
        )

    os.makedirs("models/checkpoints", exist_ok=True)
    model.save_model("models/checkpoints/two_tower_latest.pth")
    logger.info("Two-Tower model saved")
    return model


def train_ranking_model(config):
    if create_ranking_model is None:
        logger.warning("Ranking model unavailable (xgboost not installed). Skipping.")
        return None

    logger.info("Training ranking model...")
    user_features, item_features, interactions = generate_synthetic_data()

    data = interactions.merge(user_features, on="user_id").merge(item_features, on="item_id")
    ranking_features = pd.DataFrame({
        "user_age": data["age"] / 100,
        "user_is_premium": (data["subscription_tier"] == "premium").astype(int),
        "item_quality": data["quality_score"],
        "item_freshness": data["freshness_score"],
        "age_quality_product": (data["age"] / 100) * data["quality_score"],
    })
    for col in data.columns:
        if "feat_" in col:
            ranking_features[col] = data[col]

    X_train, X_val, y_train, y_val = train_test_split(
        ranking_features, data["label"].values, test_size=0.2, random_state=42
    )
    model = create_ranking_model("xgboost", config.get("model.ranking.xgboost", {}))
    model.fit(X_train, y_train, X_val, y_val)

    os.makedirs("models/checkpoints", exist_ok=True)
    model.save("models/checkpoints/xgboost_ranker.pkl")
    logger.info("Ranking model saved")
    return model


def main():
    logger.info("Starting training pipeline...")
    config = get_config()
    train_two_tower_model(config)
    train_ranking_model(config)
    logger.info("Training pipeline completed. Models saved in models/checkpoints/")


if __name__ == "__main__":
    main()
