"""Health and metrics endpoints."""

from datetime import datetime
from prometheus_client import generate_latest
from ..schemas import HealthResponse


def register_health_routes(app, service) -> None:

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "initialized": service.initialized,
        }

    @app.get("/metrics")
    async def metrics():
        return generate_latest()
