"""Keep the deployed lexical tables reproducible from their credited source snapshots."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from scripts.build_lexical_resources import build


def test_packaged_lexical_tables_match_offline_rebuild(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assets = root / "wideseek" / "linguistic_data"
    build(root / "scripts" / "lexical_inputs", tmp_path)
    assert json.loads((tmp_path / "sources.json").read_bytes()) == json.loads((assets / "sources.json").read_bytes())
    for resource in assets.glob("*.json.gz"):
        # Compare payloads, allowing gzip versions to encode the same bytes differently.
        assert gzip.decompress((tmp_path / resource.name).read_bytes()) == gzip.decompress(resource.read_bytes())
