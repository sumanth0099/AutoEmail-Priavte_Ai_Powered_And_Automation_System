"""Pydantic schemas for request validation and response serialization."""

from app.schemas.email_schema import EmailInput, HealthResponse, ProcessedEmailResponse

__all__ = ["EmailInput", "ProcessedEmailResponse", "HealthResponse"]
