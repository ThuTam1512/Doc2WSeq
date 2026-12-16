from __future__ import annotations

import re

from typing import Iterable, List, Sequence


class Tokenizer:
    """Regex-based tokenizer that preserves common token shapes.

    Goals:
    - Avoid losing meaning for abbreviations (e.g., U.S., U.S.A).
    - Keep hyphenated entities as single tokens (e.g., New-York).
    - Handle apostrophes and contractions in a deterministic way.

    Output is a list of string tokens. This class does not change global casing;
    downstream pipeline stages may lowercase after lemmatization.

    Core algorithm (`tokenize`):
    1) Find candidate tokens using a composite regex that matches, in priority:
        abbreviations, hyphenated words, apostrophe-words, plain words.
    2) Canonicalize unicode apostrophes to ASCII and strip trailing dots on
        abbreviations.
    3) Expand contractions into two tokens when possible:
        - irregular contractions from a lookup table (e.g., can't -> can + not)
        - suffix-based expansions (e.g., 're -> are)
        - special handling for "'s" (emit base + "'s" marker; lemmatizer decides)
    4) Apply minimum token length filtering.
    """

    _abbr = r"(?:[A-Za-z]\.){2,}[A-Za-z]?\.?"
    _hyphen = r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+"
    _word_apostrophe = r"[A-Za-z0-9]+(?:['\u2019][A-Za-z0-9]+)+"
    _word = r"[A-Za-z0-9]+"
    _token_re = re.compile(rf"{_abbr}|{_hyphen}|{_word_apostrophe}|{_word}")
    _CONTRACTION_MAP = {
        "'ll": "will",
        "'re": "are",
        "'ve": "have",
        "'d": "would",
        "'m": "am",
        "n't": "not",
    }
    _SPECIAL_CONTRACTIONS = {
        "can't": ("can", "not"),
        "won't": ("will", "not"),
        "shan't": ("shall", "not"),
    }

    def __init__(self, min_token_length: int = 1) -> None:
        """Initializes the tokenizer with minimum token length."""
        self._min_token_length = max(1, int(min_token_length))

    def tokenize(self, text: str | None) -> List[str]:
        """Tokenizes a single text string into a list of tokens."""
        if text is None:
            return []
        stripped = text.strip()
        if not stripped:
            return []
        raw_tokens = self._token_re.findall(stripped)
        if not raw_tokens:
            return []

        tokens: List[str] = []
        min_len = self._min_token_length
        for token in raw_tokens:
            if not token:
                continue

            token = token.replace("\u2019", "'")

            if "." in token and token.endswith(".") and len(token) > 1:
                token = token.rstrip(".")

            token = token.strip()
            if not token:
                continue

            lower = token.lower()

            special = self._SPECIAL_CONTRACTIONS.get(lower)
            if special is not None:
                base, full = special
                if len(base) >= min_len:
                    tokens.append(base)
                if len(full) >= min_len:
                    tokens.append(full)
                continue

            expanded = None
            if lower.endswith("'s") and len(token) > 2:
                base = token[:-2].strip("'")
                if base:
                    if len(base) >= min_len:
                        tokens.append(base)
                    tokens.append("'s")
                continue

            for suffix, full in self._CONTRACTION_MAP.items():
                if lower.endswith(suffix) and len(token) > len(suffix):
                    base = token[:-len(suffix)]
                    base = base.strip("'")
                    if base:
                        expanded = (base, full)
                    break

            if expanded is not None:
                base, full = expanded
                if len(base) >= min_len:
                    tokens.append(base)
                if len(full) >= min_len:
                    tokens.append(full)
                continue

            if token.endswith("'") and len(token) > 1:
                token = token[:-1].strip()
                if not token:
                    continue

            if len(token) < min_len:
                continue
            tokens.append(token)
        return tokens

    def tokenize_all(self, documents: Iterable[str]) -> List[List[str]]:
        """Tokenizes a batch of documents while preserving order."""
        return [self.tokenize(doc) for doc in documents]

    def get_unique_tokens(self, text: str | None) -> List[str]:
        """Returns unique tokens in first-appearance order."""
        seen: set[str] = set()
        unique: List[str] = []
        for token in self.tokenize(text):
            if token not in seen:
                seen.add(token)
                unique.append(token)
        return unique
