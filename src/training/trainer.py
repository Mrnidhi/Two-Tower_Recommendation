"""Two-Tower model trainer with early stopping, LR scheduling, and checkpointing."""

import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger
from tqdm import tqdm

from ..models.towers import TwoTowerModel


class TwoTowerTrainer:
    """Trainer for the Two-Tower recommendation model."""

    def __init__(
        self,
        model: TwoTowerModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("learning_rate", 0.001),
            weight_decay=config.get("weight_decay", 1e-5),
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )

        self.early_stopping_patience = config.get("early_stopping_patience", 5)
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        self.checkpoint_dir = Path(config.get("checkpoint_dir", "models/checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            user_features = batch["user_features"].to(self.device)
            pos_item_features = batch["pos_item_features"].to(self.device)

            user_embeddings = self.model.get_user_embeddings(
                {"numerical": user_features, "categorical": {}}
            )
            pos_item_embeddings = self.model.get_item_embeddings(
                {"numerical": pos_item_features, "categorical": {}}
            )

            # Mixed loss: explicit negatives for ranking accuracy + in-batch for coverage
            if "neg_item_features" in batch:
                neg_item_features = batch["neg_item_features"].to(self.device)
                batch_size, num_neg, feat_dim = neg_item_features.shape
                neg_item_features_flat = neg_item_features.view(-1, feat_dim)

                neg_item_embeddings = self.model.get_item_embeddings(
                    {"numerical": neg_item_features_flat, "categorical": {}}
                )
                explicit_loss = self.model.contrastive_loss(
                    user_embeddings, pos_item_embeddings, neg_item_embeddings
                )
                in_batch_loss = self.model.in_batch_negative_loss(
                    user_embeddings, pos_item_embeddings
                )
                loss = 0.7 * explicit_loss + 0.3 * in_batch_loss
            else:
                loss = self.model.in_batch_negative_loss(
                    user_embeddings, pos_item_embeddings
                )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.train_losses.append(avg_loss)
        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            user_features = batch["user_features"].to(self.device)
            pos_item_features = batch["pos_item_features"].to(self.device)

            user_embeddings = self.model.get_user_embeddings(
                {"numerical": user_features, "categorical": {}}
            )
            pos_item_embeddings = self.model.get_item_embeddings(
                {"numerical": pos_item_features, "categorical": {}}
            )
            loss = self.model.in_batch_negative_loss(user_embeddings, pos_item_embeddings)

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        self.val_losses.append(avg_loss)
        return avg_loss

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "user_tower_state": self.model.user_tower.state_dict(),
            "item_tower_state": self.model.item_tower.state_dict(),
            "temperature": self.model.temperature,
            "user_bias": self.model.user_bias,
            "item_bias": self.model.item_bias,
            "optimizer_state": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        torch.save(checkpoint, self.checkpoint_dir / "two_tower_latest.pth")
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "two_tower_best.pth")
            logger.info(f"Saved best model at epoch {epoch}")

    def train(self, num_epochs: int):
        logger.info(f"Starting training for {num_epochs} epochs on {self.device}")

        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            self.scheduler.step(val_loss)

            logger.info(
                f"Epoch {epoch}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Time: {time.time() - start_time:.1f}s"
            )

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self.save_checkpoint(epoch, is_best)

            if self.patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        logger.info(f"Training completed. Best val loss: {self.best_val_loss:.4f}")

    def get_training_history(self) -> Dict[str, List[float]]:
        return {"train_losses": self.train_losses, "val_losses": self.val_losses}
