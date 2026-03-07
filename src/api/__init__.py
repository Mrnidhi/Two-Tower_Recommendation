"""API module for the recommendation system."""

from .app import create_app, get_service
from .schemas import (
    RecommendationRequest, RecommendationResponse, RecommendationItem,
    FeedbackRequest, HealthResponse, StatusResponse,
)

__all__ = [
    "create_app", "get_service",
    "RecommendationRequest", "RecommendationResponse", "RecommendationItem",
    "FeedbackRequest", "HealthResponse", "StatusResponse",
]
