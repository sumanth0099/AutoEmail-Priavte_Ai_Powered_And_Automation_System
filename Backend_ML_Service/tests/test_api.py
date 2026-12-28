"""Unit and API tests for the AutoEmail ML Processing Service."""

from contextlib import contextmanager
from pathlib import Path

import joblib
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.main import ServiceContainer, create_app
from app.services.classification import EmailClassificationService
from app.services.embedding import EMBEDDING_DIMENSION, EmbeddingService
from app.services.phishing_detection import PhishingDetectionService
from app.services.priority_prediction import PriorityPredictionService
from app.services.team_assignment import TeamAssignmentService


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, _query):
        return _FakeResult(self._rows)


class _DummyDB:
    def __init__(self, rows=None):
        self._rows = rows or []

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def check_health(self) -> str:
        return "connected"

    @contextmanager
    def connection(self):
        yield _FakeConn(self._rows)


class _StubSentimentService:
    is_loaded = True

    def predict_batch(self, texts):
        return ["POSITIVE" for _ in texts]


class _StubEmbeddingService:
    is_loaded = True

    def embed_batch(self, texts):
        return [[0.01] * EMBEDDING_DIMENSION for _ in texts]


def _save_temp_sklearn_models(tmp_path: Path):
    texts = [
        "Buy our enterprise product subscription discount offer",
        "Request pricing quote for 50 seats sales inquiry",
        "Invoice payment receipt overdue billing statement",
        "Quarterly tax invoice and wire transfer finance",
        "Urgent server outage production down critical incident",
        "Cannot login error ticket customer support help",
        "Verify your bank password immediately suspended click link",
        "Reset account credentials urgent security alert phishing",
    ]

    cls_labels = ["SALES", "SALES", "FINANCE", "FINANCE", "SUPPORT", "SUPPORT", "GENERAL", "GENERAL"]
    cls_pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))])
    cls_pipe.fit(texts, cls_labels)
    cls_path = tmp_path / "cls.joblib"
    joblib.dump(cls_pipe, cls_path)

    pri_labels = ["LOW", "LOW", "MEDIUM", "MEDIUM", "CRITICAL", "HIGH", "HIGH", "CRITICAL"]
    pri_pipe = Pipeline(
        [("tfidf", TfidfVectorizer()), ("clf", RandomForestClassifier(n_estimators=10, random_state=42))]
    )
    pri_pipe.fit(texts, pri_labels)
    pri_path = tmp_path / "pri.joblib"
    joblib.dump(pri_pipe, pri_path)

    phi_labels = [0, 0, 0, 0, 0, 0, 1, 1]
    phi_pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))])
    phi_pipe.fit(texts, phi_labels)
    phi_path = tmp_path / "phi.joblib"
    joblib.dump(phi_pipe, phi_path)

    return cls_path, pri_path, phi_path


def test_health_degraded_when_models_missing():
    app = create_app(load_models_on_startup=False)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "degraded"
        assert body["team_assignment_status"] == "postgres_dynamic_lookup"


def test_process_emails_returns_503_when_sklearn_models_not_trained():
    app = create_app(load_models_on_startup=False)
    sample_payload = [
        {
            "message_id": "msg-1",
            "subject": "Pricing inquiry",
            "body": "Please send a quote.",
        }
    ]
    with TestClient(app) as client:
        response = client.post("/process-emails", json=sample_payload)
        assert response.status_code == 503
        assert "not loaded" in response.json()["detail"].lower()


def test_process_emails_exact_16_fields_and_team_assignment(tmp_path: Path):
    cls_path, pri_path, phi_path = _save_temp_sklearn_models(tmp_path)

    cls_svc = EmailClassificationService(cls_path)
    pri_svc = PriorityPredictionService(pri_path)
    phi_svc = PhishingDetectionService(phi_path)
    cls_svc.load()
    pri_svc.load()
    phi_svc.load()

    fake_db = _DummyDB(
        rows=[
            ("Sales Team", ["SALES"]),
            ("Customer Support", ["SUPPORT"]),
            ("Finance Team", ["FINANCE"]),
            ("General Team", ["GENERAL"]),
            ("Developer Team", ["GENERAL"]),
        ]
    )

    app = create_app(load_models_on_startup=False)
    with TestClient(app) as client:
        app.state.services = ServiceContainer(
            db=fake_db,
            classification=cls_svc,
            priority=pri_svc,
            phishing=phi_svc,
            sentiment=_StubSentimentService(),
            team_assignment=TeamAssignmentService(db=fake_db),
            embedding=_StubEmbeddingService(),
        )

        payload = [
            {
                "message_id": "18f123abc456",
                "sender_name": "John Smith",
                "sender_email": "john@example.com",
                "receiver": "support@company.com",
                "subject": "Issue with my recent order",
                "body": "Cannot login error ticket customer support help.",
                "received_at": "2026-12-12T10:30:00.000Z",
                "read_status": "UNREAD",
                "category": "PERSONAL",
            },
            {
                "message_id": "empty-fields-1",
                "sender_name": "Empty Sender",
                "sender_email": "empty@example.com",
                "receiver": "sales@company.com",
                "subject": None,
                "body": "",
                "received_at": "2026-12-12T11:00:00.000Z",
                "read_status": "UNREAD",
                "category": "CATEGORY_PROMOTIONS",
            },
        ]

        response = client.post("/process-emails", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert [item["message_id"] for item in data] == ["18f123abc456", "empty-fields-1"]

        expected_keys = {
            "message_id",
            "sender_name",
            "sender_email",
            "receiver",
            "subject",
            "body",
            "received_at",
            "read_status",
            "category",
            "email_category",
            "classification_confidence",
            "priority",
            "phishing_score",
            "sentiment",
            "assigned_team",
            "embedding",
        }
        first = data[0]
        assert set(first.keys()) == expected_keys
        assert first["assigned_team"] == "Customer Support"
        assert len(first["embedding"]) == 384
        assert "priority_confidence" not in first
        assert "sentiment_confidence" not in first


def test_team_assignment_dynamic_postgres_and_deterministic_selection():
    fake_db = _DummyDB(
        rows=[
            ("Sales Team", ["SALES"]),
            ("General Team", ["GENERAL"]),
            ("Developer Team", ["GENERAL"]),
        ]
    )
    svc = TeamAssignmentService(db=fake_db)

    assert svc.assign_team("SALES") == "Sales Team"
    assert svc.assign_team("GENERAL") == "General Team"
    assert svc.assign_team("FINANCE") == "Unassigned"


def test_embedding_cosine_similarity_and_parse_helper():
    raw = "[" + ", ".join(["0.5"] * EMBEDDING_DIMENSION) + "]"
    parsed = EmbeddingService.parse_embedding_text(raw)
    assert len(parsed) == EMBEDDING_DIMENSION
    assert EmbeddingService.cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert EmbeddingService.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
