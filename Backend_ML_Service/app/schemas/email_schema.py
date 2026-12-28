"""Request and response schemas for AutoEmail ML processing."""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EmailBase(BaseModel):
    """Shared original email fields sent by n8n and preserved in the API response."""

    model_config = ConfigDict(extra="allow")

    message_id: str = Field(..., min_length=1, description="Unique message identifier.")
    sender_name: Optional[str] = Field(default=None)
    sender_email: Optional[str] = Field(default=None)
    receiver: Optional[str] = Field(default=None)
    subject: Optional[str] = Field(default="")
    body: Optional[str] = Field(default="")
    received_at: Optional[Union[str, int]] = Field(default=None)
    read_status: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None, description="Original Gmail category.")

    @field_validator("message_id")
    @classmethod
    def _validate_message_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message_id must not be blank")
        return stripped


class EmailInput(EmailBase):
    """Single incoming email payload from n8n."""

    def combined_text(self) -> str:
        """Combine subject and body into a single text string for ML inference."""
        subject_part = (self.subject or "").strip()
        body_part = (self.body or "").strip()
        if subject_part and body_part:
            return f"{subject_part}\n{body_part}"
        return subject_part or body_part


class ProcessedEmailResponse(EmailBase):
    """Processed email payload returned to n8n with the 7 generated fields attached."""

    email_category: str = Field(..., description="Predicted business email category.")
    classification_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score for email_category."
    )
    priority: str = Field(..., description="Predicted priority: CRITICAL, HIGH, MEDIUM, or LOW.")
    phishing_score: float = Field(
        ..., ge=0.0, le=100.0, description="Phishing probability score between 0 and 100."
    )
    sentiment: str = Field(..., description="Predicted sentiment: POSITIVE, NEGATIVE, or NEUTRAL.")
    assigned_team: str = Field(..., description="Assigned team name or 'Unassigned'.")
    embedding: List[float] = Field(
        ..., min_length=384, max_length=384, description="384-dimensional vector embedding."
    )


class HealthResponse(BaseModel):
    """Health check response describing service, model, and database readiness."""

    status: str
    database: str
    models: Dict[str, Any]
    team_assignment_status: str
