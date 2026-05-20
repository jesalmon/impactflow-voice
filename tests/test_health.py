import main as main_module
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


def test_health_returns_ok_when_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "SenseVoice-Small"}


def test_health_returns_503_when_model_none(client):
    original = main_module.model
    main_module.model = None
    response = client.get("/health")
    main_module.model = original
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}
