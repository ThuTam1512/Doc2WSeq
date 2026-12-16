from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Dict, Iterable, List, Optional


def _is_simple_word(token: str) -> bool:
    """Checks if token consists only of alphabetic characters."""
    return token.isalpha()

def _edit_distance_le1(a: str, b: str) -> bool:
    """Checks if Levenshtein edit distance between strings is at most 1."""

    if a == b:
        return True

    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False

    if la == lb:
        mismatches = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                mismatches += 1
                if mismatches > 1:
                    return False
        return True

    if la > lb:
        a, b = b, a
        la, lb = lb, la

    i = 0
    j = 0
    skipped = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        skipped += 1
        if skipped > 1:
            return False
        j += 1

    return True


@dataclass(slots=True)
class SpellCorrectorConfig:
    """Configuration for the conservative spell-correction stage."""

    max_edit_distance: int = 1
    min_token_length: int = 4


class SpellCorrector:
    """Conservative spell-corrector for token streams.

    The corrector is designed to be safe for NLP pipelines:
    - It runs before POS tagging and lemmatization.
    - It avoids changing tokens that look like proper nouns or acronyms.
    - It corrects only when a dictionary suggests a close correction.
    - It enforces a maximum edit distance (default ≤ 1).
    - It memoizes per-token results for performance.
    """

    def __init__(self, *, language: str = "en", config: Optional[SpellCorrectorConfig] = None) -> None:
        """Initializes the spell corrector with language and configuration."""
        self._language = language
        self._config = config or SpellCorrectorConfig()
        self._spell = None

        self._cache: Dict[str, str] = {}
        self._cache_lock = Lock()

        try:
            from spellchecker import SpellChecker

            self._spell = SpellChecker(language=language)
        except Exception:
            self._spell = None

    @property
    def available(self) -> bool:
        """Return True if a spellchecking backend was successfully loaded."""
        return self._spell is not None

    def correct_token(self, token: str) -> str:
        """Corrects a single token using cached results."""
        if not token:
            return token

        with self._cache_lock:
            cached = self._cache.get(token)
        if cached is not None:
            return cached

        corrected = self._correct_token_uncached(token)
        with self._cache_lock:
            self._cache[token] = corrected
        return corrected

    def _correct_token_uncached(self, token: str) -> str:
        """Corrects a token without caching, applying conservative rules."""
        if self._spell is None:
            return token

        if len(token) < self._config.min_token_length:
            return token

        if token.isupper() or token[:1].isupper():
            return token

        if not _is_simple_word(token):
            return token

        original = token
        lower = token.lower()

        unknown = self._spell.unknown([lower])
        if not unknown:
            return original

        candidate = self._spell.correction(lower)
        if not candidate or candidate == lower:
            return original

        if self._config.max_edit_distance <= 1:
            if not _edit_distance_le1(lower, candidate):
                return original
        else:
            return original

        return candidate

    def correct_documents(self, documents: Iterable[Iterable[str]]) -> List[List[str]]:
        """Corrects all tokens in a batch of tokenized documents."""
        return [[self.correct_token(t) for t in doc] for doc in documents]
