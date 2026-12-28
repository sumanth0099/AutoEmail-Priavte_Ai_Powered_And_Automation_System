"""FastAPI application entrypoint for the AutoEmail AI/ML Processing Service."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings, get_settings
from app.database.connection import DatabaseManager
from app.services.classification import EmailClassificationService
from app.services.embedding import EmbeddingService
from app.services.phishing_detection import PhishingDetectionService
from app.services.priority_prediction import PriorityPredictionService
from app.services.sentiment_analysis import SentimentAnalysisService
from app.services.team_assignment import TeamAssignmentService


@dataclass
class ServiceContainer:
    """Holds singleton service instances loaded during application lifespan."""

    db: DatabaseManager
    classification: EmailClassificationService
    priority: PriorityPredictionService
    phishing: PhishingDetectionService
    sentiment: SentimentAnalysisService
    team_assignment: TeamAssignmentService
    embedding: EmbeddingService


def build_services(settings: Settings) -> ServiceContainer:
    """Instantiate all database and ML service components."""
    db = DatabaseManager(settings)
    return ServiceContainer(
        db=db,
        classification=EmailClassificationService(
            settings.resolve_path(settings.classification_model_path)
        ),
        priority=PriorityPredictionService(
            settings.resolve_path(settings.priority_model_path)
        ),
        phishing=PhishingDetectionService(
            settings.resolve_path(settings.phishing_model_path)
        ),
        sentiment=SentimentAnalysisService(
            model_name=settings.sentiment_model_name,
            batch_size=settings.inference_batch_size,
        ),
        team_assignment=TeamAssignmentService(db=db),
        embedding=EmbeddingService(
            model_name=settings.embedding_model_name,
            batch_size=settings.inference_batch_size,
        ),
    )


def create_app(load_models_on_startup: bool = True) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        services = build_services(settings)
        services.db.open()

        if load_models_on_startup:
            services.classification.load()
            services.priority.load()
            services.phishing.load()
            services.sentiment.load()
            services.embedding.load()

        application.state.services = services
        try:
            yield
        finally:
            services.db.close()

    application = FastAPI(
        title="AutoEmail AI/ML Processing Service",
        description=(
            "Single-service FastAPI backend performing email classification, priority "
            "prediction, phishing scoring, DistilBERT sentiment analysis, team assignment, "
            "and Sentence Transformer vector embeddings for n8n."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
