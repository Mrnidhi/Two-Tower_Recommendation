"""Management endpoints for models, features, and A/B testing."""

from datetime import datetime
from fastapi import Query


def register_management_routes(app, service) -> None:

    @app.post("/models/reload")
    async def reload_models():
        service._load_models()
        return {"status": "success", "message": "Models reloaded"}

    @app.post("/features/materialize")
    async def materialize_features(
        start_date: datetime = Query(...),
        end_date: datetime = Query(default=None),
    ):
        end_date = end_date or datetime.now()
        service.feature_store.materialize_features(start_date, end_date)
        return {"status": "success", "message": "Materialization started"}

    @app.get("/ab/status")
    async def ab_test_status():
        return {"enabled": False, "message": "A/B testing not configured"}

    @app.post("/ab/configure")
    async def configure_ab_test(
        traffic_percentage: float = Query(..., ge=0, le=100),
    ):
        return {"status": "not_implemented", "message": "A/B testing not configured"}
