"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from psycopg.conninfo import make_conninfo


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for the AutoEmail ML service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # PostgreSQL settings
    db_host: str = Field(default="localhost")
    db_port: int = Field(default=5432)
    db_name: str = Field(default="email_system")
    db_user: str = Field(default="postgres")
    db_password: str = Field(default="")

    # Trained Scikit-learn model paths
    classification_model_path: str = Field(default="app/models/classification_model.joblib")
    priority_model_path: str = Field(default="app/models/priority_model.joblib")
    phishing_model_path: str = Field(default="app/models/phishing_model.joblib")

    # Pre-trained Transformer models
    sentiment_model_name: str = Field(
        default="lxyuan/distilbert-base-multilingual-cased-sentiments-student"
    )
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")

    # Runtime settings
    inference_batch_size: int = Field(default=32, ge=1, le=256)
    log_level: str = Field(default="INFO")

    def resolve_path(self, relative_or_absolute: str) -> Path:
        """Resolve a model or data path relative to the project root."""
        path = Path(relative_or_absolute)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def postgres_conninfo(self) -> str:
        """Build a safely escaped PostgreSQL libpq connection string from DB_* variables."""
        return make_conninfo(
            host=self.db_host,
            port=self.db_port,
            dbname=self.db_name,
            user=self.db_user,
            password=self.db_password,
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
