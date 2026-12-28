"""API endpoints for AutoEmail ML processing and health monitoring."""

import logging
from typing import List

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.email_schema import EmailInput, HealthResponse, ProcessedEmailResponse
from app.services.sklearn_base import ModelNotLoadedError

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Report service, ML model readiness, and PostgreSQL connectivity."""
    services = request.app.state.services
    model_status = {
        "email_classification": services.classification.is_loaded,
        "priority_prediction": services.priority.is_loaded,
        "phishing_detection": services.phishing.is_loaded,
        "sentiment_analysis": services.sentiment.is_loaded,
        "embedding": services.embedding.is_loaded,
    }
    db_status = services.db.check_health()
    overall = "ok" if all(model_status.values()) else "degraded"
    return HealthResponse(
        status=overall,
        database=db_status,
        models=model_status,
        team_assignment_status=services.team_assignment.status,
    )


@router.post("/process-emails", response_model=List[ProcessedEmailResponse], tags=["ML Processing"])
def process_emails(
    emails: List[EmailInput],
    request: Request,
) -> List[ProcessedEmailResponse]:
    """Process a batch of emails from n8n across all six ML operations."""
    if not emails:
        return []

    services = request.app.state.services
    combined_texts = [email.combined_text() for email in emails]

    try:
        classifications = services.classification.predict_batch(combined_texts)
        priorities = services.priority.predict_batch(combined_texts)
        phishing_scores = services.phishing.predict_batch(combined_texts)
        sentiments = services.sentiment.predict_batch(combined_texts)

        predicted_categories = [category for category, _ in classifications]
        assigned_teams = services.team_assignment.assign_batch(predicted_categories)
        embeddings = services.embedding.embed_batch(combined_texts)
    except ModelNotLoadedError as exc:
        logger.warning("ML processing rejected because required model is not loaded: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error while processing batch of %d emails.", len(emails))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process email batch: {exc}",
        ) from exc

    results: List[ProcessedEmailResponse] = []
    for idx, email in enumerate(emails):
        email_category, classification_confidence = classifications[idx]
        payload = email.model_dump()
        payload.update(
            {
                "email_category": email_category,
                "classification_confidence": classification_confidence,
                "priority": priorities[idx],
                "phishing_score": phishing_scores[idx],
                "sentiment": sentiments[idx],
                "assigned_team": assigned_teams[idx],
                "embedding": embeddings[idx],
            }
        )
        results.append(ProcessedEmailResponse(**payload))

    return results
