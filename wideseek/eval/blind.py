"""Offline pooled judgments from explicitly supplied, de-identified search snapshots."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..models import source_engine
from .metrics import document_id, ndcg_at_k


class _FileRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Page(_FileRecord):
    url: str
    title: str
    evidence: str = ""

    @field_validator("url")
    @classmethod
    def public_link(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None or parts.password is not None:
            raise ValueError("expected a web URL without embedded credentials")
        return value


class Question(_FileRecord):
    query: str = Field(min_length=1)
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None

    def case_id(self) -> tuple[str, frozenset[str], frozenset[str]]:
        return (self.query, frozenset(d.strip().lower() for d in self.include_domains or []),
                frozenset(d.strip().lower() for d in self.exclude_domains or []))


class Snapshot(Question):
    sources: dict[str, list[Page]]
    runs: dict[str, list[Page]] = Field(min_length=1)


class ReviewItem(Question):
    id: str
    page: Page
    grade: int | None = Field(default=None, ge=0, le=3)
    supported: bool | None = None
    wrong_target: bool | None = None

    @model_validator(mode="after")
    def consistent_labels(self) -> ReviewItem:
        if self.supported and not self.page.evidence.strip():
            raise ValueError("support requires a returned passage")
        if self.wrong_target and self.grade and self.grade >= 2:
            raise ValueError("a wrong target cannot be a relevant answer")
        return self

    def fingerprint(self) -> str:
        fields = self.model_dump_json(include={"query", "include_domains", "exclude_domains", "page"}, exclude_none=True)
        return hashlib.sha256(fields.encode()).hexdigest()


class _AnswerKey(_FileRecord):
    top_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    rankings: list[dict[str, list[str]]]
    fingerprints: dict[str, str]


T = TypeVar("T", bound=_FileRecord)


def _records(path: Path, model: type[T]) -> Iterator[T]:
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield model.model_validate_json(line)
                except ValidationError:
                    # Input may contain fields the operator did not intend to export.
                    raise ValueError(f"invalid {model.__name__} on line {number}") from None


def rrf(sources: dict[str, list[Page]], k: int) -> list[Page]:
    """One vote per underlying source and document, at its best one-based rank."""
    if k <= 0:
        raise ValueError("rrf_k must be positive")
    votes: dict[tuple[str, str], int] = {}
    representatives: dict[str, tuple[int, str, Page]] = {}
    for source, pages in sorted(sources.items()):
        engine = source_engine(source)
        for rank, page in enumerate(pages, 1):
            doc = document_id(page.url)
            voter = (engine, doc)
            votes[voter] = min(votes.get(voter, rank), rank)
            # Prefer the best observed rank, with a stable tie break across lists.
            if doc not in representatives or (rank, source) < representatives[doc][:2]:
                representatives[doc] = (rank, source, page)
    scores: dict[str, float] = defaultdict(float)
    for (_, doc), rank in votes.items():
        scores[doc] += 1 / (k + rank)
    return [representatives[doc][2] for doc in sorted(scores, key=lambda doc: (-scores[doc], doc))]


def prepare(snapshot: Path, output: Path, *, top_k: int = 10, rrf_k: int = 60, seed: int | None = None) -> int:
    """Create a reviewer sheet and a separate operator key in a new directory."""
    if top_k <= 0 or rrf_k <= 0:
        raise ValueError("top_k and rrf_k must be positive")
    rng = random.Random(seed)
    rankings: list[dict[str, list[str]]] = []
    fingerprints: dict[str, str] = {}
    review: list[ReviewItem] = []
    systems: set[str] | None = None
    queries: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    for case in _records(snapshot, Snapshot):
        case_id = case.case_id()
        if case_id in queries or "rrf" in case.runs:
            raise ValueError("each scoped question must be unique and rrf is reserved for the baseline")
        queries.add(case_id)
        if systems is not None and systems != case.runs.keys():
            raise ValueError("supply the same systems for each query, using [] for a miss")
        systems = set(case.runs)
        by_page: dict[Page, str] = {}
        runs: dict[str, list[str]] = {}
        for name, pages in {**case.runs, "rrf": rrf(case.sources, rrf_k)}.items():
            ids: list[str] = []
            for page in pages[:top_k]:
                if page not in by_page:
                    item_id = f"{rng.getrandbits(128):032x}"
                    item = ReviewItem(id=item_id, query=case.query, include_domains=case.include_domains,
                                      exclude_domains=case.exclude_domains, page=page)
                    by_page[page] = item_id
                    fingerprints[item_id] = item.fingerprint()
                    review.append(item)
                ids.append(by_page[page])
            runs[name] = ids
        rankings.append(runs)
    if not rankings:
        raise ValueError("empty snapshot")
    rng.shuffle(review)
    key = _AnswerKey(top_k=top_k, rrf_k=rrf_k, rankings=rankings, fingerprints=fingerprints)
    if output.exists():
        raise FileExistsError("choose a new output directory")
    with TemporaryDirectory(dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir(mode=0o700)
        (bundle / "review.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in review), encoding="utf-8")
        (bundle / "key.json").write_text(key.model_dump_json(), encoding="utf-8")
        bundle.rename(output)
    return len(review)


def score(directory: Path) -> dict[str, dict[str, float | int]]:
    """Macro-average over all cases, including empty rankings. Ideal gains are shared."""
    key = _AnswerKey.model_validate_json((directory / "key.json").read_bytes())
    labels: dict[str, ReviewItem] = {}
    for item in _records(directory / "review.jsonl", ReviewItem):
        if item.id in labels or key.fingerprints.get(item.id) != item.fingerprint():
            raise ValueError("unknown, duplicated, or edited review item")
        if item.grade is None or item.supported is None or item.wrong_target is None:
            raise ValueError("complete all three judgments before scoring")
        labels[item.id] = item
    if labels.keys() != key.fingerprints.keys():
        raise ValueError("incomplete reviewer sheet")
    totals: dict[str, dict[str, float | int]] = {}
    for runs in key.rankings:
        best: dict[str, int] = {}
        for ids in runs.values():
            for ident in ids:
                item = labels[ident]
                doc = document_id(item.page.url)
                best[doc] = max(best.get(doc, 0), item.grade or 0)
        ideal = sorted(best.values(), reverse=True)
        for system, ids in runs.items():
            stats = totals.setdefault(system, {"queries": 0, "ndcg": 0.0, "supported_at_3": 0.0, "wrong_target_at_1": 0.0})
            items = [labels[i] for i in ids]
            seen: set[str] = set()
            grades = []
            for item in items:
                doc = document_id(item.page.url)
                grades.append(0 if doc in seen else (item.grade or 0))
                seen.add(doc)
            stats["queries"] += 1
            stats["ndcg"] += ndcg_at_k(grades, ideal, key.top_k)
            stats["supported_at_3"] += any(it.grade == 3 and it.supported for it in items[:3])
            stats["wrong_target_at_1"] += bool(items and items[0].wrong_target)
    for stats in totals.values():
        for name in ("ndcg", "supported_at_3", "wrong_target_at_1"):
            stats[name] = round(stats[name] / stats["queries"], 4)
    return totals
