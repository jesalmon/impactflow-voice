import main as main_module
from fastapi.testclient import TestClient


def test_health_returns_ok_when_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "SenseVoice-Small"}


def test_health_returns_503_when_model_none(client, monkeypatch):
    monkeypatch.setattr(main_module, "model", None)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}


def test_health_returns_503_when_vad_model_none(client, monkeypatch):
    monkeypatch.setattr(main_module, "vad_model", None)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}
