"""Feature engineering pipeline for recommendation system."""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
from loguru import logger
from sklearn.preprocessing import StandardScaler, LabelEncoder


class FeatureEngineer:
    """Handles feature engineering for user, item, and interaction data."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_stats: Dict = {}

    def create_user_features(
        self, user_data: pd.DataFrame, interaction_data: pd.DataFrame,
        timestamp: datetime,
    ) -> pd.DataFrame:
        user_df = pl.from_pandas(user_data)
        interaction_df = pl.from_pandas(interaction_data)

        features = self._calculate_user_activity_features(interaction_df, timestamp)
        features = features.join(
            user_df.select(["user_id", "age", "gender", "location",
                            "signup_date", "device_type", "subscription_tier"]),
            on="user_id", how="left",
        )
        return features.to_pandas()

    def create_item_features(
        self, item_data: pd.DataFrame, interaction_data: pd.DataFrame,
        timestamp: datetime,
    ) -> pd.DataFrame:
        item_df = pl.from_pandas(item_data)
        interaction_df = pl.from_pandas(interaction_data)

        popularity_features = self._calculate_item_popularity_features(interaction_df, timestamp)
        features = popularity_features.join(
            item_df.select(["item_id", "title", "category", "subcategory",
                            "publish_timestamp", "content_length", "author"]),
            on="item_id", how="left",
        )
        return features.to_pandas()

    def create_interaction_features(
        self, user_features: pd.DataFrame, item_features: pd.DataFrame,
        interaction_pairs: List[Tuple[str, str]],
    ) -> pd.DataFrame:
        interaction_df = pd.DataFrame(interaction_pairs, columns=["user_id", "item_id"])
        features = interaction_df.merge(
            user_features, on="user_id", how="left", suffixes=("", "_user")
        ).merge(item_features, on="item_id", how="left", suffixes=("", "_item"))
        return features

    def create_streaming_features(
        self, event_stream: pd.DataFrame, window_minutes: int = 5,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        current_time = datetime.now()
        window_start = current_time - timedelta(minutes=window_minutes)
        windowed = event_stream[event_stream["timestamp"] >= window_start]

        user_features = windowed.groupby("user_id").agg({
            "event_type": lambda x: (x == "click").sum(),
            "item_id": "count",
            "category": lambda x: len(set(x)),
            "dwell_time": "mean",
            "session_id": lambda x: len(set(x)),
        }).rename(columns={
            "event_type": f"clicks_{window_minutes}min",
            "item_id": f"views_{window_minutes}min",
            "category": f"categories_{window_minutes}min",
            "dwell_time": f"avg_dwell_time_{window_minutes}min",
            "session_id": f"sessions_{window_minutes}min",
        })

        item_features = windowed.groupby("item_id").agg({
            "event_type": lambda x: (x == "click").sum(),
            "user_id": "count",
        }).rename(columns={
            "event_type": f"clicks_{window_minutes}min",
            "user_id": f"views_{window_minutes}min",
        })
        item_features[f"ctr_{window_minutes}min"] = (
            item_features[f"clicks_{window_minutes}min"]
            / (item_features[f"views_{window_minutes}min"] + 1e-6)
        )

        return user_features, item_features

    def _calculate_user_activity_features(
        self, interaction_df: pl.DataFrame, timestamp: datetime,
    ) -> pl.DataFrame:
        windows = {
            "1h": timedelta(hours=1),
            "24h": timedelta(hours=24),
            "7d": timedelta(days=7),
        }
        features = []
        for window_name, window_delta in windows.items():
            window_start = timestamp - window_delta
            windowed = interaction_df.filter(pl.col("timestamp") >= window_start)
            window_features = windowed.group_by("user_id").agg([
                pl.col("event_type").filter(pl.col("event_type") == "click")
                    .count().alias(f"clicks_{window_name}"),
                pl.col("event_type").count().alias(f"views_{window_name}"),
                pl.col("dwell_time").mean().alias(f"avg_view_time_{window_name}"),
                pl.col("category").n_unique().alias(f"categories_{window_name}"),
            ])
            features.append(window_features)

        result = features[0]
        for feat in features[1:]:
            result = result.join(feat, on="user_id", how="outer")
        return result.fill_null(0)

    def _calculate_item_popularity_features(
        self, interaction_df: pl.DataFrame, timestamp: datetime,
    ) -> pl.DataFrame:
        windows = {
            "1h": timedelta(hours=1),
            "24h": timedelta(hours=24),
            "7d": timedelta(days=7),
        }
        features = []
        for window_name, window_delta in windows.items():
            window_start = timestamp - window_delta
            windowed = interaction_df.filter(pl.col("timestamp") >= window_start)
            window_features = windowed.group_by("item_id").agg([
                pl.col("event_type").filter(pl.col("event_type") == "click")
                    .count().alias(f"clicks_{window_name}"),
                pl.col("event_type").count().alias(f"views_{window_name}"),
            ])
            window_features = window_features.with_columns([
                (pl.col(f"clicks_{window_name}")
                 / (pl.col(f"views_{window_name}") + 1e-6))
                .alias(f"ctr_{window_name}")
            ])
            features.append(window_features)

        result = features[0]
        for feat in features[1:]:
            result = result.join(feat, on="item_id", how="outer")
        return result.fill_null(0)

    def encode_categorical_features(
        self, features: pd.DataFrame, categorical_columns: List[str],
    ) -> pd.DataFrame:
        encoded = features.copy()
        for col in categorical_columns:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                encoded[f"{col}_encoded"] = self.encoders[col].fit_transform(
                    features[col].fillna("unknown")
                )
            else:
                known = set(self.encoders[col].classes_)
                features[col] = features[col].apply(
                    lambda x: x if x in known else "unknown"
                )
                encoded[f"{col}_encoded"] = self.encoders[col].transform(
                    features[col].fillna("unknown")
                )
        return encoded

    def scale_numerical_features(
        self, features: pd.DataFrame, numerical_columns: List[str], fit: bool = True,
    ) -> pd.DataFrame:
        scaled = features.copy()
        for col in numerical_columns:
            if col not in self.scalers:
                self.scalers[col] = StandardScaler()
            if fit:
                scaled[f"{col}_scaled"] = self.scalers[col].fit_transform(features[[col]])
            else:
                scaled[f"{col}_scaled"] = self.scalers[col].transform(features[[col]])
        return scaled

    def create_embedding_features(
        self, text_data: List[str], embedding_model: Optional[Any] = None,
    ) -> np.ndarray:
        if embedding_model is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(max_features=128)
            return vectorizer.fit_transform(text_data).toarray()
        return embedding_model.encode(text_data)

    def save_feature_stats(self, path: str):
        import json
        stats = {
            "encoders": {
                col: list(enc.classes_) for col, enc in self.encoders.items()
            },
            "scalers": {
                col: {"mean": float(s.mean_[0]), "std": float(s.scale_[0])}
                for col, s in self.scalers.items()
            },
        }
        with open(path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved feature statistics to {path}")
