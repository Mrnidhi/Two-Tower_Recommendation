"""Ranking models for re-ranking retrieved candidates."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import lightgbm as lgb
from deepctr_torch.models import DeepFM as DeepFMBase
from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from sklearn.preprocessing import LabelEncoder, StandardScaler
from loguru import logger


class RankingModel(ABC):
    """Abstract base class for ranking models."""

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray,
            X_val: Optional[pd.DataFrame] = None, y_val: Optional[np.ndarray] = None):
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        pass


class XGBoostRanker(RankingModel):

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.model = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.params = {
            "objective": self.config.get("objective", "binary:logistic"),
            "n_estimators": self.config.get("n_estimators", 100),
            "max_depth": self.config.get("max_depth", 8),
            "learning_rate": self.config.get("learning_rate", 0.1),
            "subsample": self.config.get("subsample", 0.8),
            "colsample_bytree": self.config.get("colsample_bytree", 0.8),
            "gamma": self.config.get("gamma", 0.1),
            "reg_alpha": self.config.get("reg_alpha", 0.01),
            "reg_lambda": self.config.get("reg_lambda", 0.01),
            "random_state": self.config.get("random_state", 42),
            "n_jobs": self.config.get("n_jobs", -1),
            "eval_metric": self.config.get("eval_metric", "auc"),
            "early_stopping_rounds": self.config.get("early_stopping_rounds", 10),
            "verbosity": 1,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training XGBoost ranking model...")
        self.feature_names = list(X_train.columns)
        X_train_scaled = self.scaler.fit_transform(X_train)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(self.scaler.transform(X_val), y_val)]

        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(X_train_scaled, y_train, eval_set=eval_set, verbose=True)

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X[self.feature_names])
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: str):
        import joblib
        joblib.dump({
            "model": self.model, "scaler": self.scaler,
            "feature_names": self.feature_names, "config": self.config,
        }, path)

    def load(self, path: str):
        import joblib
        d = joblib.load(path)
        self.model, self.scaler = d["model"], d["scaler"]
        self.feature_names, self.config = d["feature_names"], d["config"]

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return dict(zip(self.feature_names, self.model.feature_importances_))


class LightGBMRanker(RankingModel):

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.model = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.params = {
            "objective": self.config.get("objective", "binary"),
            "metric": self.config.get("metric", "auc"),
            "n_estimators": self.config.get("n_estimators", 100),
            "max_depth": self.config.get("max_depth", 8),
            "learning_rate": self.config.get("learning_rate", 0.1),
            "num_leaves": self.config.get("num_leaves", 31),
            "subsample": self.config.get("subsample", 0.8),
            "colsample_bytree": self.config.get("colsample_bytree", 0.8),
            "reg_alpha": self.config.get("reg_alpha", 0.01),
            "reg_lambda": self.config.get("reg_lambda", 0.01),
            "random_state": self.config.get("random_state", 42),
            "n_jobs": self.config.get("n_jobs", -1),
            "verbosity": 1,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training LightGBM ranking model...")
        self.feature_names = list(X_train.columns)
        X_train_scaled = self.scaler.fit_transform(X_train)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(self.scaler.transform(X_val), y_val)]

        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(
            X_train_scaled, y_train, eval_set=eval_set,
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(10)],
        )

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X[self.feature_names])
        return self.model.predict_proba(X_scaled)[:, 1]

    def save(self, path: str):
        import joblib
        joblib.dump({
            "model": self.model, "scaler": self.scaler,
            "feature_names": self.feature_names, "config": self.config,
        }, path)

    def load(self, path: str):
        import joblib
        d = joblib.load(path)
        self.model, self.scaler = d["model"], d["scaler"]
        self.feature_names, self.config = d["feature_names"], d["config"]

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return dict(zip(self.feature_names, self.model.feature_importances_))


class DeepFMRanker(RankingModel):

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.model = None
        self.feature_columns = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.embedding_dim = self.config.get("embedding_dim", 10)
        self.hidden_units = self.config.get("hidden_units", [256, 128, 64])
        self.dropout_rate = self.config.get("dropout_rate", 0.2)
        self.learning_rate = self.config.get("learning_rate", 0.001)
        self.batch_size = self.config.get("batch_size", 1024)
        self.epochs = self.config.get("epochs", 10)
        self.device = self.config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _prepare_features(self, X: pd.DataFrame, fit: bool = True):
        X_processed = X.copy()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                X_processed[col] = self.label_encoders[col].fit_transform(
                    X[col].fillna("unknown")
                )
            else:
                le = self.label_encoders[col]
                X_processed[col] = X[col].fillna("unknown").apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

        if fit:
            X_processed[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        else:
            X_processed[numerical_cols] = self.scaler.transform(X[numerical_cols])

        if fit:
            self.feature_columns = []
            for col in categorical_cols:
                nunique = X_processed[col].nunique()
                self.feature_columns.append(
                    SparseFeat(col, vocabulary_size=nunique + 1,
                               embedding_dim=min(self.embedding_dim, (nunique + 1) // 2))
                )
            for col in numerical_cols:
                self.feature_columns.append(DenseFeat(col, 1))

        return X_processed, self.feature_columns

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training DeepFM ranking model...")
        X_train_processed, feature_columns = self._prepare_features(X_train, fit=True)

        self.model = DeepFMBase(
            linear_feature_columns=feature_columns,
            dnn_feature_columns=feature_columns,
            dnn_hidden_units=self.hidden_units,
            dnn_dropout=self.dropout_rate,
            device=self.device,
        )
        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["auc"])

        feature_names = get_feature_names(feature_columns)
        train_input = {name: X_train_processed[name].values for name in feature_names}

        val_data = None
        if X_val is not None and y_val is not None:
            X_val_processed, _ = self._prepare_features(X_val, fit=False)
            val_input = {name: X_val_processed[name].values for name in feature_names}
            val_data = (val_input, y_val)

        self.model.fit(train_input, y_train, batch_size=self.batch_size,
                       epochs=self.epochs, verbose=1, validation_data=val_data)

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not trained yet")
        X_processed, _ = self._prepare_features(X, fit=False)
        feature_names = get_feature_names(self.feature_columns)
        model_input = {name: X_processed[name].values for name in feature_names}
        return self.model.predict(model_input, batch_size=self.batch_size).flatten()

    def save(self, path: str):
        import joblib
        torch.save(self.model.state_dict(), f"{path}.pth")
        joblib.dump({
            "feature_columns": self.feature_columns,
            "label_encoders": self.label_encoders,
            "scaler": self.scaler, "config": self.config,
        }, f"{path}.pkl")

    def load(self, path: str):
        import joblib
        d = joblib.load(f"{path}.pkl")
        self.feature_columns = d["feature_columns"]
        self.label_encoders = d["label_encoders"]
        self.scaler, self.config = d["scaler"], d["config"]

        self.model = DeepFMBase(
            linear_feature_columns=self.feature_columns,
            dnn_feature_columns=self.feature_columns,
            dnn_hidden_units=self.hidden_units,
            dnn_dropout=self.dropout_rate,
            device=self.device,
        )
        self.model.load_state_dict(torch.load(f"{path}.pth", map_location=self.device))
        self.model.eval()

    def get_feature_importance(self) -> Dict[str, float]:
        logger.warning("Feature importance not available for DeepFM")
        return {}


def create_ranking_model(
    model_type: str, config: Optional[Dict[str, Any]] = None
) -> RankingModel:
    """Factory function to create a ranking model."""
    models = {
        "xgboost": XGBoostRanker,
        "lightgbm": LightGBMRanker,
        "deepfm": DeepFMRanker,
    }
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")
    return models[model_type](config)
