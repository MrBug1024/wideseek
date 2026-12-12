"""Page-local media descriptions shared by extraction, retrieval and consumers."""

from __future__ import annotations

from typing import Any

from .extraction.passages import match_tokens

Media = dict[str, list[dict[str, Any]]]


def image_labels(image: dict[str, Any], page_url: str, *, include_adjacent: bool = False) -> tuple[str, ...]:
    """Only descriptions attached to this image on this exact published page."""
    if image.get("evidence_origin") != "page" or image.get("source_url") != page_url:
        return ()
    keys = ("caption", "alt", "title", "adjacent_text") if include_adjacent else ("caption", "alt", "title")
    return tuple(dict.fromkeys(value for key in keys if isinstance(value := image.get(key), str) and value.strip()))


def image_overlap(labels: tuple[str, ...], terms: set[str]) -> float:
    """Rank individual images, keeping a document's other images out of its score."""
    return max((len(terms.intersection(match_tokens(label))) / max(1, len(terms)) for label in labels), default=0.0)


def ranked_images(images: list[dict[str, Any]], page_url: str, query: str) -> list[dict[str, Any]]:
    terms = set(match_tokens(query))

    def relevance(image: dict[str, Any]) -> tuple[float, float]:
        direct = image_overlap(image_labels(image, page_url), terms)
        nearby = image_overlap(image_labels(image, page_url, include_adjacent=True), terms)
        # Neighbouring prose is a lead until verified against the picture.
        return max(direct, 0.5 * nearby), direct

    return sorted(images, key=relevance, reverse=True)


def merge_media(first: Media, second: Media) -> Media:
    """Join records for a single page. Never promote an index title to page-provided alt text."""
    result: Media = {}
    for kind in dict.fromkeys((*first, *second)):
        records: dict[str, dict[str, Any]] = {}
        for item in (*first.get(kind, []), *second.get(kind, [])):
            url = item.get("url")
            if not isinstance(url, str) or not url:
                continue
            prev = records.get(url)
            if prev is None:
                records[url] = dict(item)
            elif kind == "images" and item.get("evidence_origin") == "page":
                if prev.get("evidence_origin") == "page" and prev.get("source_url") == item.get("source_url"):
                    records[url] = {**prev, **{key: value for key, value in item.items() if value}}
                else:
                    records[url] = dict(item)
            # A thumbnail or image title supplied by an index is a discovery lead.
            # Keep the exact full image described on the page for presentation.
        result[kind] = list(records.values())
    return result
