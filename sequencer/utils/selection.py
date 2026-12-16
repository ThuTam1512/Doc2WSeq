"""Utility helpers for selecting top-k items from mappings or iterables.

Provides a small helper used by the UI to list the top scoring terms.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Sequence, Tuple


def top_k_from_mapping(items: Iterable[Tuple[Any, float]], k: int) -> List[Tuple[Any, float]]:
    """Returns the top-k items by value in descending order."""
    if k <= 0:
        return []

    # Convert to list so we can sort; items might be a view or generator.
    pairs: List[Tuple[Any, float]] = list(items)
    # Defensive: ensure each pair is (key, numeric value).
    try:
        pairs.sort(key=lambda it: it[1], reverse=True)
    except Exception:
        # If values are not directly comparable, fall back to stable sorting by
        # their string representation of the score (best-effort).
        pairs.sort(key=lambda it: str(it[1]), reverse=True)

    return pairs[:k]


__all__ = ["top_k_from_mapping"]
