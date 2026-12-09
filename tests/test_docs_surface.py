"""W-20: the OpenAPI schema and Swagger UI must match what README advertises."""

from __future__ import annotations

from fastapi.testclient import TestClient

from wideseek.api.app import create_app


def test_openapi_schema_is_served() -> None:
    client = TestClient(create_app())
    resp = client.get("/openapi.json")
    assert resp.status_code == 200, resp.text
    schema = resp.json()
    assert schema["info"]["title"] == "WideSeek"
    paths = schema["paths"]
    assert "/search" in paths
    assert "/contents" in paths
    assert "/answer" in paths


def test_swagger_ui_is_served_under_api_docs() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/docs")
    assert resp.status_code == 200
    body = resp.text.lower()
    assert "swagger" in body
    assert "/openapi.json" in body


def test_redoc_is_available() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/redoc")
    assert resp.status_code == 200
    assert "redoc" in resp.text.lower()


def test_spa_docs_route_is_unchanged() -> None:
    client = TestClient(create_app())
    resp = client.get("/docs")
    assert resp.status_code == 200
    assert "<html" in resp.text.lower()
    # /docs remains the SPA documentation page, not Swagger UI.
    assert "swagger" not in resp.text.lower()
