from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok_when_qdrant_up():
    with patch("app.main.qdrant_status", return_value="ok"):
        res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "qdrant": "ok"}


def test_health_reports_unreachable_qdrant():
    with patch("app.main.qdrant_status", return_value="unreachable"):
        res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["qdrant"] == "unreachable"
