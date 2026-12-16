"""Stop-word filtering utilities for the Python port."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


class StopWordFilter:
    """Removes stop words from token sequences with multi-language support."""

    _DEFAULT_SOURCE = "custom"
    _FALLBACK_LANGUAGE = "en"
    _STOPWORD_CACHE: Dict[Tuple[str, str], Set[str]] = {}
    _STOPWORD_FILE_CACHE: Dict[str, Dict[str, List[str]]] = {}

    def __init__(
        self,
        stop_words: Iterable[str] | None = None,
        language: str = "en",
        source: str = "custom",
        *,
        assume_lowercase: bool = False,
    ) -> None:
        """Initializes the stop word filter with language and source."""
        source = "custom"  # Force custom source only
        if stop_words is None:
            stop_words = self.load_stopwords(language, source)
        self._stop_words: frozenset[str] = frozenset(word.lower() for word in stop_words)
        self._language = language
        self._source = source
        self._assume_lowercase = assume_lowercase

    @classmethod
    def load_stopwords(cls, language: str = "en", source: str = "local") -> Set[str]:
        """Loads stopwords from JSON bundle for specified source."""
        normalized_source = (source or cls._DEFAULT_SOURCE).lower()
        normalized_language = language.lower()
        cache_key = (normalized_source, normalized_language)

        if cache_key in cls._STOPWORD_CACHE:
            return cls._STOPWORD_CACHE[cache_key]

        stopword_map = cls._load_stopword_map(normalized_source)
        if not stopword_map:
            # Fall back to default source if the requested bundle is missing
            if normalized_source != cls._DEFAULT_SOURCE:
                print(f"⚠ Stopword source '{normalized_source}' unavailable, falling back to '{cls._DEFAULT_SOURCE}'")
                return cls.load_stopwords(language, cls._DEFAULT_SOURCE)
            print("⚠ No stopword data available; returning empty set")
            return set()

        if normalized_language not in stopword_map:
            fallback_lang = cls._FALLBACK_LANGUAGE if cls._FALLBACK_LANGUAGE in stopword_map else next(iter(stopword_map))
            print(
                f"⚠ Language '{normalized_language}' not found in '{normalized_source}' bundle; "
                f"using '{fallback_lang}' instead"
            )
            normalized_language = fallback_lang

        words = {word.lower() for word in stopword_map.get(normalized_language, [])}
        cls._STOPWORD_CACHE[cache_key] = words
        print(f"✓ Loaded {len(words)} stopwords for language '{normalized_language}' from '{normalized_source}'")
        return words

    @classmethod
    def _load_stopword_map(cls, source: str) -> Dict[str, List[str]]:
        """Loads and caches raw stopword mapping for a source file."""
        normalized_source = source or cls._DEFAULT_SOURCE
        if normalized_source not in cls._STOPWORD_FILE_CACHE:
            file_path = cls._build_stopword_file_path(normalized_source)
            if not file_path.exists():
                print(f"⚠ Stopword file '{file_path.name}' not found")
                cls._STOPWORD_FILE_CACHE[normalized_source] = {}
                return {}
            try:
                with open(file_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                cls._STOPWORD_FILE_CACHE[normalized_source] = {
                    lang.lower(): words for lang, words in data.items()
                }
            except Exception as exc:
                print(f"⚠ Failed to parse stopword file '{file_path.name}': {exc}")
                cls._STOPWORD_FILE_CACHE[normalized_source] = {}
        return cls._STOPWORD_FILE_CACHE[normalized_source]

    @classmethod
    def _build_stopword_file_path(cls, source: str) -> Path:
        """Builds the file path for a stopword source."""
        filename = f"stop_word_{source}.json"
        return Path(__file__).parent / filename

    @classmethod
    def get_available_languages(cls, source: str = "local") -> List[str]:
        """Returns list of available languages from JSON file."""
        stopword_map = cls._load_stopword_map(source.lower())
        if not stopword_map and source.lower() != cls._DEFAULT_SOURCE:
            return cls.get_available_languages(cls._DEFAULT_SOURCE)
        return sorted(stopword_map.keys()) or [cls._FALLBACK_LANGUAGE]

    @classmethod
    def get_language_info(cls) -> Dict[str, Dict[str, str]]:
        """Returns mapping of language codes to full names."""
        return {
            "af": {"name": "Afrikaans", "native": "Afrikaans"},
            "ar": {"name": "Arabic", "native": "العربية"},
            "hy": {"name": "Armenian", "native": "Հայերեն"},
            "eu": {"name": "Basque", "native": "Euskara"},
            "bn": {"name": "Bengali", "native": "বাংলা"},
            "br": {"name": "Breton", "native": "Brezhoneg"},
            "bg": {"name": "Bulgarian", "native": "Български"},
            "ca": {"name": "Catalan", "native": "Català"},
            "zh": {"name": "Chinese", "native": "中文"},
            "hr": {"name": "Croatian", "native": "Hrvatski"},
            "cs": {"name": "Czech", "native": "Čeština"},
            "da": {"name": "Danish", "native": "Dansk"},
            "nl": {"name": "Dutch", "native": "Nederlands"},
            "en": {"name": "English", "native": "English"},
            "eo": {"name": "Esperanto", "native": "Esperanto"},
            "et": {"name": "Estonian", "native": "Eesti"},
            "fi": {"name": "Finnish", "native": "Suomi"},
            "fr": {"name": "French", "native": "Français"},
            "gl": {"name": "Galician", "native": "Galego"},
            "de": {"name": "German", "native": "Deutsch"},
            "el": {"name": "Greek", "native": "Ελληνικά"},
            "gu": {"name": "Gujarati", "native": "ગુજરાતી"},
            "ha": {"name": "Hausa", "native": "Hausa"},
            "he": {"name": "Hebrew", "native": "עברית"},
            "hi": {"name": "Hindi", "native": "हिन्दी"},
            "hu": {"name": "Hungarian", "native": "Magyar"},
            "id": {"name": "Indonesian", "native": "Bahasa Indonesia"},
            "ga": {"name": "Irish", "native": "Gaeilge"},
            "it": {"name": "Italian", "native": "Italiano"},
            "ja": {"name": "Japanese", "native": "日本語"},
            "ko": {"name": "Korean", "native": "한국어"},
            "ku": {"name": "Kurdish", "native": "Kurdî"},
            "la": {"name": "Latin", "native": "Latina"},
            "lt": {"name": "Lithuanian", "native": "Lietuvių"},
            "lv": {"name": "Latvian", "native": "Latviešu"},
            "ms": {"name": "Malay", "native": "Bahasa Melayu"},
            "mr": {"name": "Marathi", "native": "मराठी"},
            "no": {"name": "Norwegian", "native": "Norsk"},
            "fa": {"name": "Persian", "native": "فارسی"},
            "pl": {"name": "Polish", "native": "Polski"},
            "pt": {"name": "Portuguese", "native": "Português"},
            "ro": {"name": "Romanian", "native": "Română"},
            "ru": {"name": "Russian", "native": "Русский"},
            "sk": {"name": "Slovak", "native": "Slovenčina"},
            "sl": {"name": "Slovenian", "native": "Slovenščina"},
            "so": {"name": "Somali", "native": "Soomaali"},
            "st": {"name": "Southern Sotho", "native": "Sesotho"},
            "es": {"name": "Spanish", "native": "Español"},
            "sw": {"name": "Swahili", "native": "Kiswahili"},
            "sv": {"name": "Swedish", "native": "Svenska"},
            "tl": {"name": "Tagalog", "native": "Tagalog"},
            "th": {"name": "Thai", "native": "ไทย"},
            "tr": {"name": "Turkish", "native": "Türkçe"},
            "uk": {"name": "Ukrainian", "native": "Українська"},
            "ur": {"name": "Urdu", "native": "اردو"},
            "vi": {"name": "Vietnamese", "native": "Tiếng Việt"},
            "yo": {"name": "Yoruba", "native": "Yorùbá"},
            "zu": {"name": "Zulu", "native": "isiZulu"},
        }

    def filter(self, tokens: Sequence[str]) -> List[str]:
        """Filters stop words from a token sequence."""
        if self._assume_lowercase:
            stop_words = self._stop_words
            return [token for token in tokens if token not in stop_words]
        return [token for token in tokens if token.lower() not in self._stop_words]

    def filter_all(self, tokenized_documents: Sequence[Sequence[str]]) -> List[List[str]]:
        """Filters stop words from multiple documents."""
        return [self.filter(tokens) for tokens in tokenized_documents]

    def is_stop_word(self, token: str) -> bool:
        """Checks if a token is a stop word."""
        return token.lower() in self._stop_words

    def add_stop_words(self, *words: str) -> None:
        """Adds custom stop words to the filter."""
        for word in words:
            self._stop_words.add(word.lower())

    def get_language(self) -> str:
        """Returns the current language code."""
        return self._language
    
    def get_stopword_count(self) -> int:
        """Returns the number of stopwords loaded."""
        return len(self._stop_words)
