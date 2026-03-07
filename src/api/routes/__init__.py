"""API routes module."""

from .health import register_health_routes
from .recommendations import register_recommendation_routes
from .management import register_management_routes

__all__ = [
    "register_health_routes",
    "register_recommendation_routes",
    "register_management_routes",
]
