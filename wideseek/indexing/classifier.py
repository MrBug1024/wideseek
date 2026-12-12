"""Classify retrieved documents using structured types, resource identity and lexical evidence."""
from __future__ import annotations

import re
from urllib.parse import urlsplit

from ..models import guess_category


class CategoryClassifier:
    _inst: CategoryClassifier | None = None

    @classmethod
    def get(cls) -> CategoryClassifier:
        if cls._inst is None:
            cls._inst = CategoryClassifier()
        return cls._inst

    def classify_one(self, url: str, title: str = "", summary: str = "") -> str:
        parts = urlsplit(url)
        slug = parts.path.rstrip("/").split("/")[-1].casefold()
        # A personal page often identifies the named subject in its own address.
        if re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)+", title) and all(w.istitle() for w in title.split()):
            if slug in title.casefold().split():
                return "people"
        return guess_category(url, title, summary)

    def classify_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        """items: (url, title, summary) -> category labels."""
        return [self.classify_one(u, t, s) for u, t, s in items]
