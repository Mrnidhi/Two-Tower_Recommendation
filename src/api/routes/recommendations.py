"""Recommendation endpoints."""

from ..schemas import RecommendationRequest, RecommendationResponse, FeedbackRequest


def register_recommendation_routes(app, service) -> None:

    @app.post("/recommend", response_model=RecommendationResponse)
    async def get_recommendations(request: RecommendationRequest):
        return await service.get_recommendations(request)

    @app.post("/feedback")
    async def submit_feedback(feedback: FeedbackRequest):
        return await service.process_feedback(feedback)
