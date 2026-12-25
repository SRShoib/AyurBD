"""Settings, the app factory, CORS, the error shape and start-up failures."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.errors import ApiError
from backend.app.main import create_app
from backend.app.services import Services
from backend.app.settings import Settings, load_settings


def test_settings_file_loads_and_environment_wins():
    base = load_settings(env={})
    assert base.cors_origins == ["http://localhost:3000"] and base.device is None
    changed = load_settings(env={"AYUR_CORS_ORIGINS": "http://a:1, http://b:2",
                                 "AYUR_DEVICE": "cpu", "AYUR_MAX_UPLOAD_MB": "3"})
    assert changed.cors_origins == ["http://a:1", "http://b:2"]
    assert changed.device == "cpu" and changed.max_upload_mb == 3


@pytest.fixture
def app():
    app = create_app(Services(Settings()))

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret detail")

    @app.get("/gone")
    def gone():
        raise ApiError("unavailable", disclaimer="D", emergency="E")

    @app.get("/number")
    def number(n: int):
        return n

    return app


def test_errors_have_one_shape_and_echo_nothing(app):
    with TestClient(app, raise_server_exceptions=False) as client:
        crash = client.get("/boom")
        assert crash.status_code == 500 and "secret" not in crash.text
        assert crash.json()["error"]["code"] == "internal_error"
        assert client.get("/nowhere").json()["error"]["code"] == "not_found"
        bad = client.get("/number?n=my-private-symptom")
        assert bad.status_code == 422 and "private" not in bad.text
        assert bad.json()["error"]["message_bn"]
        assert client.get("/gone").json() == {
            "error": {"code": "unavailable", "message": "This service is not available right now.",
                      "message_bn": "এই সেবাটি এখন পাওয়া যাচ্ছে না।"},
            "disclaimer": "D", "emergency": "E"}


def test_cors_allows_only_the_frontend(app):
    with TestClient(app) as client:
        ok = client.get("/nowhere", headers={"Origin": "http://localhost:3000"})
        assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
        other = client.get("/nowhere", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in other.headers


def test_a_part_that_fails_to_load_is_recorded():
    services = Services(Settings())

    def broken():
        raise FileNotFoundError("x")

    assert services.load("remedy", broken) is None
    assert services.failed == {"remedy": "FileNotFoundError"}
    assert services.load("kb", lambda: 5) == 5
