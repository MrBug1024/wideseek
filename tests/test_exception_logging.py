"""W-14: swallowed exceptions must leave a log line, never fail silently."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "wideseek"
CORE_MODULES = ["auth.py", "cache.py", "db.py", "searxng_mgr.py"]
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical"}


def _has_log(handler: ast.ExceptHandler) -> bool:
    for node in ast.walk(handler):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in LOG_METHODS:
            return True
        if isinstance(func, ast.Name) and func.id in {"log", "logger"}:
            return True
    return False


def _is_pass_only(handler: ast.ExceptHandler) -> bool:
    return all(isinstance(stmt, (ast.Pass, ast.Continue)) for stmt in handler.body)


def _handlers(path: Path) -> list[ast.ExceptHandler]:
    tree = ast.parse(path.read_text("utf-8"))
    return [node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)]


def test_core_modules_log_every_exception() -> None:
    offenders = []
    for name in CORE_MODULES:
        for handler in _handlers(PACKAGE / name):
            if not _has_log(handler):
                kind = ast.unparse(handler.type) if handler.type else "bare"
                offenders.append(f"{name}:{handler.lineno} (except {kind})")
    assert not offenders, "silent handlers in security/persistence modules: " + ", ".join(offenders)


def test_no_pass_only_handlers_anywhere() -> None:
    offenders = [
        f"{path.relative_to(PACKAGE)}:{handler.lineno}"
        for path in PACKAGE.rglob("*.py")
        for handler in _handlers(path)
        if _is_pass_only(handler) and not _has_log(handler)
    ]
    assert not offenders, "handlers that swallow exceptions without logging: " + ", ".join(offenders)
