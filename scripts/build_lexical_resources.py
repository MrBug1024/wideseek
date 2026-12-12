"""Build the lexical reference index from public corpora, without search judgments.

The versioned input snapshots and their acquisition notes live in scripts/lexical_inputs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import jieba


def write_data(path: Path, value: object) -> None:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def read_dictionary(archive: Path) -> tuple[dict[str, str], dict[str, str], Counter[str]]:
    glosses: dict[str, str] = {}
    characters: dict[str, str] = {}
    counts: Counter[str] = Counter()
    with ZipFile(archive) as zipped:
        for line in zipped.read("cedict_ts.u8").decode("utf-8-sig").splitlines():
            row = re.fullmatch(r"(\S+) (\S+) \[.+?\] /(.+)/", line)
            if not row:
                continue
            traditional, simplified, senses = row.groups()
            if len(traditional) == len(simplified) == 1 and traditional != simplified:
                characters.setdefault(traditional, simplified)
            counts.update(set(re.findall(r"[a-z]+", senses.lower())))
            for sense in senses.split("/"):
                phrase = re.sub(r"\([^()]*\)", " ", sense).split(";")[0].strip().removeprefix("to ")
                if re.fullmatch(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,3}", phrase):
                    glosses.setdefault(simplified, phrase.lower())
                    break
    return glosses, characters, counts


def words(raw: str, translations: dict[int, str]) -> Counter[str]:
    # Drop external references, HTML and infobox templates; do not learn publisher reputations.
    raw = re.sub(r"<ref\b[^>]*/>|<ref\b[^>]*>.*?</ref\s*>|<!--.*?-->|https?://\S+", " ", raw, flags=re.I | re.S)
    for _ in range(4):
        raw = re.sub(r"\{\{[^{}]*\}\}", " ", raw)
    raw = re.sub(r"\[\[([^]\n|]+)\|([^]\n]+)]]", r"\2", raw)
    counts: Counter[str] = Counter()
    for chunk in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z][a-zA-Z0-9-]*", raw.translate(translations)):
        if chunk.isascii():
            counts[chunk.lower()] += 1
        else:
            counts.update(t for t in jieba.cut_for_search(chunk) if len(t) > 1)
    return counts


def build(inputs: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    dictionary = inputs / "cedict.zip"
    glosses, characters, background = read_dictionary(dictionary)
    write_data(output / "glosses.json.gz", [glosses, characters])
    # Represent each language separately. A ten-page English reference must not
    # drown out a short Chinese definition for the same class (or vice versa).
    documents: list[tuple[str, Counter[str], Counter[str]]] = []
    revisions = []
    translation = str.maketrans(characters)
    articles = inputs / "articles.json.gz"
    for row in json.loads(gzip.decompress(articles.read_bytes())):
        for doc in row["docs"]:
            counts = words(doc["text"], translation)
            heading = words(doc["title"], translation)
            if not counts:
                raise ValueError(f"empty reference: {doc['title']}")
            documents.append((row["label"], counts, heading))
            revisions.append({
                "label": row["label"], **{k: doc[k] for k in ("lang", "title", "revid")},
                "url": f"https://{doc['lang']}.wikipedia.org/wiki/Special:PermanentLink/{doc['revid']}",
            })
    df: Counter[str] = Counter()
    for _, counts, heading in documents:
        df.update(counts.keys() | heading.keys())
    vocab: dict[str, dict[str, float]] = {}
    for label, counts, heading in documents:
        heading.update(words(label.split(":")[-1], translation))
        for word in counts.keys() | heading.keys():
            if len(word) < 2:
                continue
            idf = math.log((len(documents) + 1) / (df[word] + 0.5))
            # Count repeated observations sublinearly. The article title is an
            # independent identification field, including names of compound topics.
            strength = math.log1p(counts[word]) * idf + math.log1p(heading[word]) * math.log1p(len(documents)) ** 2
            evidence = vocab.setdefault(word, {})
            evidence[label] = max(evidence.get(label, 0.0), round(strength, 4))
    write_data(output / "topics.json.gz", vocab)
    write_data(output / "frequency.json.gz", {k: n for k, n in background.items() if n > 1})
    manifest = {
        "license": "CC-BY-SA-4.0",
        "cedict_sha256": hashlib.sha256(dictionary.read_bytes()).hexdigest(),
        "articles_sha256": hashlib.sha256(articles.read_bytes()).hexdigest(),
        "wikipedia": revisions,
    }
    (output / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.inputs, args.output)
