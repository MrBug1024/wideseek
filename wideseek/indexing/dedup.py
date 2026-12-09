"""Near-duplicate detection with MinHash (datasketch) over character shingles."""
from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from datasketch import MinHash, MinHashLSH

log = logging.getLogger("wideseek.dedup")
_norm = re.compile(r"[\W_]+", re.UNICODE)


def _shingles(text: str, k: int = 5):
    t = _norm.sub("", text.lower())
    return {t[i : i + k] for i in range(0, max(len(t) - k + 1, 1), 2)}


def minhash(text: str, num_perm: int = 64) -> MinHash:
    m = MinHash(num_perm=num_perm)
    sh = _shingles(text)
    if not sh:
        sh = {text[i : i + 5] for i in range(0, len(text), 3)} or {"empty"}
    for s in list(sh)[:2000]:
        m.update(s.encode("utf-8", "ignore"))
    return m


class DedupIndex:
    """Persists an LSH of indexed page fingerprints to skip near-duplicates (same article syndicated on many sites)."""

    def __init__(self, path: Path, threshold: float = 0.9):
        self.path = Path(path)
        self.threshold = threshold
        self.lsh = MinHashLSH(threshold=threshold, num_perm=64)
        self.hashes: dict[str, MinHash] = {}
        self.url_of: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                with self.path.open("rb") as f:
                    d = pickle.load(f)
                self.lsh = d["lsh"]
                self.hashes = d["hashes"]
                self.url_of = d["url_of"]
            except Exception:
                log.warning("dedup index corrupted, starting fresh")
                self.lsh = MinHashLSH(threshold=self.threshold, num_perm=64)
                self.hashes = {}
                self.url_of = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump({"lsh": self.lsh, "hashes": self.hashes, "url_of": self.url_of}, f)
        tmp.replace(self.path)

    @staticmethod
    def key(url: str) -> str:
        import hashlib

        return hashlib.md5(url.encode("utf-8", "ignore")).hexdigest()

    def find_duplicate(self, url: str, text: str) -> str | None:
        """Returns the URL of an existing near-duplicate (if any)."""
        k = self.key(url)
        m = self.hashes.get(k) or minhash(text)
        if k in self.hashes:
            return url  # already indexed (same URL)
        hits = self.lsh.query(m)
        if hits:
            return self.url_of.get(hits[0], hits[0])
        return None

    def add(self, url: str, text: str) -> None:
        k = self.key(url)
        if k in self.hashes:
            return
        m = minhash(text)
        self.lsh.insert(k, m)
        self.hashes[k] = m
        self.url_of[k] = url
