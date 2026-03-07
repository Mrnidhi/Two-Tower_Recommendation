"""FastAPI application factory."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from .routes import (
    register_health_routes,
    register_recommendation_routes,
    register_management_routes,
)
from ..serving.service import RecommendationService

_service = RecommendationService()


def get_service() -> RecommendationService:
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting recommendation service...")
    await _service.initialize()
    yield
    logger.info("Shutting down recommendation service...")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Real-Time Recommendation System",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
    register_health_routes(app, _service)
    register_recommendation_routes(app, _service)
    register_management_routes(app, _service)
    return app
