from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from typing import Iterable, List, Set


@dataclass(slots=True)
class TextPreprocessorConfig:
    """Configuration knobs for the text normalization stage."""

    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_non_words: bool = True
    normalize_currency: bool = True


class TextPreprocessor:
    """Perform cleaning and normalization on raw text.

    This stage aims to remove obvious noise while preserving tokenizable signal.
    It also extracts a set of "protected" token-shapes that downstream lemmatizers
    can skip (e.g., acronyms, abbreviations, and hyphenated proper nouns).

    High-level algorithm:
    1) Optionally remove HTML tags, URLs, and emails by regex substitution.
    2) Detect and record protected token shapes from the *original* text
        (before any lowercasing).
    3) Optionally normalize currency formats (e.g., $125,000 -> 125000).
    4) Optionally remove non-word characters while keeping a small punctuation
        subset important for tokenization: '.', '-', apostrophes.
    5) Optionally lowercase.
    6) Collapse repeated whitespace and trim.
    """

    _html_tag_pattern = re.compile(r"<[^>]+>")
    _url_pattern = re.compile(r"https?://\S+|www\.\S+")
    _email_pattern = re.compile(r"\S+@\S+")
    _non_word_pattern = re.compile(r"[^a-zA-Z0-9\s\.\-\'\u2019]")
    _multi_space_pattern = re.compile(r"\s+")
    _all_caps_pattern = re.compile(r"\b([A-Z]{2,})\b")
    _capitalized_hyphen_pattern = re.compile(r"\b([A-Z][a-z]+(?:-[A-Z][a-z]+)+)\b")
    _abbreviation_pattern = re.compile(r"(?<![A-Za-z])((?:[A-Z]\.){2,}[A-Z]?)(?:\.)?(?![A-Za-z])")
    _title_abbreviation_pattern = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt)\.", re.IGNORECASE)
    _decimal_pattern = re.compile(r"(?<=\d)\.(?=\d)")
    _dot_placeholder = "\ue000"
    _currency_pattern = re.compile(r'\$([0-9,]+(?:\.[0-9]+)?)')

    def _normalize_currency(self, match: re.Match[str]) -> str:
        """Normalizes currency by removing symbols and commas."""
        return match.group(1).replace(',', '')

    def __init__(self, config: TextPreprocessorConfig | None = None) -> None:
        """Initializes the preprocessor with configuration."""
        self.config = config or TextPreprocessorConfig()
        self._protected_words: Set[str] = set()
        self._protected_lock = Lock()

    @property
    def protected_words(self) -> Set[str]:
        """Returns a copy of collected protected words."""
        return set(self._protected_words)

    def preprocess(self, text: str | None) -> str:
        """Normalizes a single text string by cleaning and standardizing."""
        if text is None or not text.strip():
            return ""
        processed = text

        if self.config.remove_html:
            processed = self._html_tag_pattern.sub(" ", processed)

        if self.config.remove_urls:
            processed = self._url_pattern.sub(" ", processed)

        if self.config.remove_emails:
            processed = self._email_pattern.sub(" ", processed)

        protected: Set[str] = set()
        for match in self._all_caps_pattern.finditer(processed):
            protected.add(match.group(1).lower())
        for match in self._capitalized_hyphen_pattern.finditer(processed):
            protected.add(match.group(1).lower())
        for match in self._abbreviation_pattern.finditer(processed):
            abbr = match.group(1).lower().rstrip(".")
            protected.add(abbr)
        for match in self._title_abbreviation_pattern.finditer(processed):
            protected.add(match.group(0).lower().rstrip("."))
        if protected:
            with self._protected_lock:
                self._protected_words.update(protected)

        if self.config.normalize_currency:
            processed = self._currency_pattern.sub(self._normalize_currency, processed)

        # Remove sentence-ending dots while preserving abbreviations and decimals.
        # - Keep dot inside abbreviations like U.S. or titles like Jr.
        # - Keep dot if next non-space char is lowercase (e.g., "Jr. in")
        # - Keep decimal points between digits
        placeholder = self._dot_placeholder
        processed = self._abbreviation_pattern.sub(
            lambda m: m.group(0).replace(".", placeholder),
            processed,
        )
        processed = self._title_abbreviation_pattern.sub(
            lambda m: m.group(0).replace(".", placeholder),
            processed,
        )
        processed = self._decimal_pattern.sub(
            lambda m: m.group(0).replace(".", placeholder),
            processed,
        )
        processed = re.sub(r"\.(?!\s*[a-z])", " ", processed)
        processed = processed.replace(placeholder, ".")

        if self.config.remove_non_words:
            processed = self._non_word_pattern.sub(" ", processed)

        if self.config.lowercase:
            processed = processed.lower()

        processed = self._multi_space_pattern.sub(" ", processed)
        return processed.strip()

    def preprocess_all(self, documents: Iterable[str]) -> List[str]:
        """Normalizes an iterable of documents while preserving order."""
        return [self.preprocess(doc) for doc in documents]
