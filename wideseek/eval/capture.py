"""Capture public-provider candidates for explicitly supplied questions in a fresh CLI process."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import config
from ..http import close_client
from ..models import ParsedQuery, SearchHit
from ..providers.base import SearchProvider
from ..retrieval.fusion import apply_filters
from ..retrieval.orchestrator import Orchestrator, SearchRequest
from .blind import Page, Question, Snapshot, _records


class _Capture(Orchestrator):
    def __init__(self) -> None:
        super().__init__()
        self.sources: dict[str, list[Page]] = {}
        self.rounds = 0

    async def _gather(self, providers: list[SearchProvider], pq: ParsedQuery, limit: int,
                      pageno: int = 1) -> dict[str, list[SearchHit]]:
        lists = await super()._gather(providers, pq, limit, pageno)
        self.rounds += 1
        for name, hits in lists.items():
            eligible = apply_filters(hits, pq)
            self.sources[f"{name}@round{self.rounds}"] = [
                Page(url=h.url, title=h.title, evidence=h.snippet or "") for h in eligible
            ]
        return lists


async def collect(questions: list[Question], top_k: int) -> list[Snapshot]:
    cases = []
    for question in questions:
        capture = _Capture()
        response = await capture.search(SearchRequest(**question.model_dump(), num_results=top_k,
                                                      use_llm=False, debug=True, include_media=False, include_links=False))
        hits = [Page(url=h["url"], title=h["title"], evidence="\n".join(h.get("highlights") or []) or h.get("snippet") or "")
                for h in response.results]
        cases.append(Snapshot(**question.model_dump(), sources=capture.sources, runs={"wideseek": hits}))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--searxng-url")
    args = parser.parse_args()
    questions = list(_records(args.questions, Question))
    if not questions or len({q.case_id() for q in questions}) != len(questions):
        parser.error("supply distinct questions, one JSON object per line")
    if args.output.exists():
        parser.error("choose a new snapshot path")
    # This entry point runs only in its own process. Use the project's public-provider
    # defaults and disposable indexes, never the console's environment, accounts or cache.
    for name in list(os.environ):
        if name.upper().startswith(("WIDESEEK_", "OIDC_")):
            del os.environ[name]
    logging.disable(logging.WARNING)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        config.Settings.model_config["env_file"] = None
        os.environ.update(WIDESEEK_DATA_DIR=str(root), WIDESEEK_CACHE_DIR=str(root / "cache"),
                          WIDESEEK_QDRANT_PATH=str(root / "qdrant"), WIDESEEK_INDEX_ON_SEARCH="false")
        if args.searxng_url:
            os.environ["WIDESEEK_SEARXNG_URL"] = args.searxng_url
        settings = config.get_settings()
        if not 1 <= args.top_k <= settings.max_results:
            parser.error(f"top-k must be between 1 and {settings.max_results}")

        async def run() -> list[Snapshot]:
            try:
                return await collect(questions, args.top_k)
            finally:
                await close_client()

        try:
            cases = asyncio.run(run())
        finally:
            config.reset_settings()
    with args.output.open("x", encoding="utf-8") as stream:
        for case in cases:
            stream.write(case.model_dump_json(exclude_none=True) + "\n")
    print(f"Captured {len(cases)} queries")


if __name__ == "__main__":
    main()
