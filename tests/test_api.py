from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from message_router.api import create_app


@pytest.fixture()
def client(model_path: Path):
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def test_health_reports_loaded_model(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model"] == "snowball+char-fold-svm"


def test_route_returns_label_confidence_decision_and_explanation(client: TestClient):
    response = client.post("/route", json={"text": "ogrenci belgesi lazim"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "document_request"
    assert body["decision"] in {"auto", "human_review"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01
    assert body["top_features"] and "text" not in body


def test_whitespace_only_message_is_sent_to_human(client: TestClient):
    body = client.post("/route", json={"text": "   "}).json()
    assert body["decision"] == "human_review" and body["label"] is None


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "a" * 1001}, {"text": 5}])
def test_invalid_payload_is_rejected(client: TestClient, payload: dict):
    assert client.post("/route", json=payload).status_code == 422


def test_intents_endpoint_lists_seven_units(client: TestClient):
    assert len(client.get("/intents").json()) == 7


def test_ui_is_served(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "Turkish message router" in response.text


def test_service_without_model_reports_it(tmp_path: Path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/route", json={"text": "merhaba"}).status_code == 503


def test_batch_route(client: TestClient):
    body = client.post("/route/batch", json={"texts": ["şifremi unuttum", "asdfgh"]}).json()
    assert [row["text"] for row in body] == ["şifremi unuttum", "asdfgh"]
    assert body[0]["label"] == "it_access"
    assert client.post("/route/batch", json={"texts": []}).status_code == 422
    assert client.post("/route/batch", json={"texts": ["a"] * 201}).status_code == 422


def test_feedback_is_off_by_default(client: TestClient):
    response = client.post("/feedback", json={"text": "staj", "label": "internship"})
    assert response.status_code == 409


def test_feedback_is_stored_when_enabled(model_path: Path, tmp_path: Path, monkeypatch):
    target = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("MESSAGE_ROUTER_FEEDBACK_FILE", str(target))
    with TestClient(create_app(model_path)) as test_client:
        ok = test_client.post("/feedback", json={"text": "staj", "label": "internship"})
        bad = test_client.post("/feedback", json={"text": "staj", "label": "nope"})
    assert ok.status_code == 201 and bad.status_code == 422
    assert target.read_text("utf-8").count("internship") == 1
