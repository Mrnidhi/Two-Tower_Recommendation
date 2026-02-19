"""Model implementations for the recommendation system."""

from .towers import TwoTowerModel, UserTower, ItemTower, create_two_tower_model

try:
    from .rankers import RankingModel, XGBoostRanker, DeepFMRanker, create_ranking_model
    _RANKING_AVAILABLE = True
except ImportError:
    _RANKING_AVAILABLE = False
    RankingModel = None
    XGBoostRanker = None
    DeepFMRanker = None
    create_ranking_model = None

__all__ = [
    "TwoTowerModel", "UserTower", "ItemTower", "create_two_tower_model",
]

if _RANKING_AVAILABLE:
    __all__.extend(["RankingModel", "XGBoostRanker", "DeepFMRanker", "create_ranking_model"])
