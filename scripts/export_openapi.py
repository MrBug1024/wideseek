"""Export the deterministic OpenAPI contract snapshot used by tests/test_architecture_boundaries.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wideseek.api.app import create_app


def render_spec() -> str:
    spec = create_app().openapi()
    return json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if docs/openapi.json is stale")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    out = root / "docs" / "openapi.json"
    rendered = render_spec()

    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current == rendered:
            print("[openapi-drift] OK")
            return 0
        print("[openapi-drift] FAIL — run: uv run python scripts/export_openapi.py")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(json.loads(rendered).get('paths', {}))} paths)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
