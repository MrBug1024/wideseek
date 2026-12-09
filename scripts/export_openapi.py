"""Export the deterministic OpenAPI contract snapshot used by tests/test_architecture_boundaries.py."""

from __future__ import annotations

import json
from pathlib import Path

from wideseek.api.app import create_app


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "docs" / "openapi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = create_app().openapi()
    out.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {out} ({len(spec.get('paths', {}))} paths)")


if __name__ == "__main__":
    main()
