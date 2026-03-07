"""Pydantic schemas for API request/response models."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    user_id: str = Field(..., description="User ID")
    context: Optional[Dict[str, Any]] = Field(default={})
    num_recommendations: int = Field(default=10, ge=1, le=100)
    filter_categories: Optional[List[str]] = None
    exclude_items: Optional[List[str]] = None


class RecommendationItem(BaseModel):
    item_id: str
    score: float
    title: Optional[str] = None
    category: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[RecommendationItem]
    model_version: str
    response_time_ms: float
    debug_info: Optional[Dict[str, Any]] = None


class FeedbackRequest(BaseModel):
    user_id: str
    item_id: str
    event_type: str = Field(..., description="click, view, like, dislike, etc.")
    timestamp: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    initialized: bool


class StatusResponse(BaseModel):
    status: str
    message: Optional[str] = None
