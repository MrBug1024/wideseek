"""P1 deterministic gates: architecture boundaries, strict external models, OpenAPI snapshot."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from pydantic import BaseModel

from wideseek.api import schemas as schema_module

PACKAGE = Path(__file__).resolve().parents[1] / "wideseek"
REPO = PACKAGE.parent

# Direct httpx client construction is the egress boundary. Keep this list shrinking:
# new code must go through wideseek.http.get_client().
ALLOWED_HTTP_CLIENTS = {
    "http.py",
    "llm/client.py",
    "mcp_server.py",
}

INPUT_MODELS = [
    "VisualSearchRequestIn",
    "FindSimilarRequestIn",
    "ContentsRequestIn",
    "DrilldownRequestIn",
    "AnswerRequestIn",
    "AgentMessageIn",
    "AgentChatRequestIn",
    "ChatCompletionsRequestIn",
    "ApiKeyCreateIn",
    "IndexRequestIn",
    "EvalCase",
    "EvalRunRequestIn",
]


def _iter_python_files() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def test_domain_packages_do_not_import_api() -> None:
    offenders: list[str] = []
    for path in _iter_python_files():
        rel = path.relative_to(PACKAGE)
        if rel.parts[0] == "api":
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "wideseek.api" or module.startswith("wideseek.api."):
                    offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "wideseek.api" or alias.name.startswith("wideseek.api."):
                        offenders.append(f"{rel}:{node.lineno}")
        if re.search(r"from (\.\.|\.)api(\.| import|$)", source):
            offenders.append(f"{rel}: relative api import")
    assert not offenders, f"domain code must not import the API layer: {offenders}"


def test_http_egress_is_allowlisted() -> None:
    found = {
        p.relative_to(PACKAGE).as_posix()
        for p in _iter_python_files()
        if re.search(r"httpx\.(AsyncClient|Client)\(", p.read_text(encoding="utf-8"))
    }
    assert found == ALLOWED_HTTP_CLIENTS, (
        "new HTTP egress detected (use wideseek.http.get_client): "
        f"{sorted(found - ALLOWED_HTTP_CLIENTS)}; shrink the allowlist for: "
        f"{sorted(ALLOWED_HTTP_CLIENTS - found)}"
    )


def test_external_request_models_forbid_extra_fields() -> None:
    for name in INPUT_MODELS:
        model = getattr(schema_module, name)
        assert issubclass(model, BaseModel), name
        extra = (model.model_config or {}).get("extra")
        assert extra == "forbid", f"{name} accepts unknown fields (extra={extra!r})"


def test_unknown_field_returns_422_not_silent_ignore() -> None:
    from fastapi.testclient import TestClient

    from wideseek.api.app import create_app

    client = TestClient(create_app())
    resp = client.post(
        "/v1/contents",
        json={"urls": ["https://example.com/"], "surprise": True},
    )
    assert resp.status_code == 422
    assert any("surprise" in str(item.get("loc")) for item in resp.json()["detail"])


def test_openapi_snapshot_matches_runtime() -> None:
    from wideseek.api.app import create_app

    snapshot = json.loads((REPO / "docs" / "openapi.json").read_text(encoding="utf-8"))
    assert create_app().openapi() == snapshot, "run `python scripts/export_openapi.py` and commit docs/openapi.json"

