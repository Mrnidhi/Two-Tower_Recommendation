"""Configuration loader with environment variable support."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from omegaconf import DictConfig, OmegaConf
from loguru import logger


# ---------------------------------------------------------------------------
# Infrastructure defaults (overridable via env vars)
# ---------------------------------------------------------------------------

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_CONSUMER_GROUP = os.getenv("KAFKA_CONSUMER_GROUP", "recsys-consumer")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
REDIS_TTL_SECONDS = int(os.getenv("REDIS_TTL_SECONDS", "3600"))

DEFAULT_EMBEDDING_DIM = 128
DEFAULT_BATCH_SIZE = 1024
MODEL_CHECKPOINT_DIR = os.getenv("MODEL_CHECKPOINT_DIR", "models/checkpoints")


class ConfigLoader:
    """Loads YAML config and applies environment variable overrides."""

    _ENV_MAPPING = {
        "RECSYS_ENV": "system.environment",
        "RECSYS_DEBUG": "system.debug",
        "REDIS_URL": "feature_store.online_store.connection_string",
        "KAFKA_BOOTSTRAP_SERVERS": "streaming.kafka.bootstrap_servers",
        "MLFLOW_TRACKING_URI": "monitoring.mlflow.tracking_uri",
        "API_HOST": "serving.api.host",
        "API_PORT": "serving.api.port",
    }

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.getenv("RECSYS_CONFIG", "configs/config.yaml")

        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._apply_env_overrides()

    def _load_config(self) -> DictConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        config = OmegaConf.create(config_dict)
        logger.info(f"Loaded configuration from {self.config_path}")
        return config

    def _apply_env_overrides(self):
        for env_var, config_path in self._ENV_MAPPING.items():
            value = os.getenv(env_var)
            if value is not None:
                OmegaConf.update(self.config, config_path, value)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return OmegaConf.select(self.config, key)
        except Exception:
            return default

    def to_dict(self) -> Dict:
        return OmegaConf.to_container(self.config, resolve=True)

    def save(self, path: str):
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
        logger.info(f"Saved configuration to {path}")


_config_instance: Optional[ConfigLoader] = None


def get_config() -> ConfigLoader:
    global _config_instance
    if _config_instance is None:
        _config_instance = ConfigLoader()
    return _config_instance


def reset_config():
    global _config_instance
    _config_instance = None
