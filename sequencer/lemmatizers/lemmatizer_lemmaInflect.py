from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from functools import lru_cache
import os
from pathlib import Path
import re
import threading
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from lemminflect import getLemma as _raw_get_lemma  # type: ignore
except Exception:  # pragma: no cover - handled at runtime
    _raw_get_lemma = None


def _ensure_lemminflect_available() -> None:
    """Ensures the lemminflect library is available, installing it via pip if necessary."""
    global _raw_get_lemma
    if _raw_get_lemma is not None:
        return
    try:
        import sys
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "lemminflect"])
        from lemminflect import getLemma as _getLemma  # type: ignore

        _raw_get_lemma = _getLemma
    except Exception as exc:  # pragma: no cover - environment specific
        raise RuntimeError(
            "LemmInflect is required for lemmatization. Please install it with 'pip install lemminflect'."
        ) from exc


# Penn Treebank morphological tags that actively carry inflection in English.
_INFLECTED_PTB_TO_UPOS: Dict[str, str] = {
    "NNS": "NOUN",
    "VBD": "VERB",
    "VBG": "VERB",
    "VBN": "VERB",
    "VBP": "VERB",
    "VBZ": "VERB",
    "JJR": "ADJ",
    "JJS": "ADJ",
    "RBR": "ADV",
    "RBS": "ADV",
}

_SUPPORTED_UPOS: Set[str] = {"NOUN", "VERB", "ADJ", "ADV"}
_UPOS_TO_POS_KEY: Dict[str, str] = {"VERB": "V", "NOUN": "N", "ADJ": "A", "ADV": "A"}
_PUNCT_PTB_TAGS: Set[str] = {"``", "''", ".", ",", ":", "-LRB-", "-RRB-", "HYPH", "SYM"}
_NOMINAL_PTB_TAGS: Set[str] = {"NN", "NNS", "NNP", "NNPS"}
_NOMINAL_OR_MOD_PTB_TAGS: Set[str] = {"JJ", "JJR", "JJS", "NN", "NNS", "NNP", "NNPS", "CD"}
_UD_QUANTIFIER_KEEP: Set[str] = {"more", "most", "less", "least"}
_THOUSANDS_NUM_RE = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_NON_VOWEL_OES_RE = re.compile(r"[^aeiou]oes$")
_NON_VOWEL_SES_RE = re.compile(r"[^aeiou]ses$")
_DOUBLE_CONSONANTS: Set[str] = set("bdgmnprt")
_HYPH_VERB_PREFIXES: Set[str] = {
    "re",
    "co",
    "de",
    "un",
    "pre",
    "post",
    "mis",
    "out",
    "over",
    "under",
    "sub",
    "inter",
    "super",
    "trans",
    "counter",
}

_PUNCT_NORM_MAP: Dict[str, str] = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
}

_PRONOUN_LEMMA_MAP: Dict[str, str] = {
    "me": "I",
    "him": "he",
    "her": "she",
    "us": "we",
    "them": "they",
    "whom": "who",
}

_MODAL_CLITIC_MAP: Dict[str, str] = {
    "ca": "can",
    "wo": "will",
    "sha": "shall",
    "'d": "would",
    "'ll": "will",
}

_CLITIC_LEMMA_MAP: Dict[str, str] = {
    "'ve": "have",
    "'re": "be",
    "'m": "be",
    "'ll": "will",
    "'d": "would",
    "ca": "can",
    "wo": "will",
    "sha": "shall",
    "n't": "not",
    "'nt": "not",
}

_DET_LEMMA_MAP: Dict[str, str] = {
    "an": "a",
    "these": "this",
    "those": "that",
}

_VERBAL_CLITIC_MAP: Dict[str, str] = {
    "gon": "go",
    "wan": "want",
    "ai": "be",
}


class _FastLemmInflectCore:
    """Thread-safe zero-deepcopy LemmInflect engine with optional WordNet OOV lexicon verification."""

    _instance: Optional["_FastLemmInflectCore"] = None
    _init_lock = threading.Lock()

    @classmethod
    def get(cls) -> "_FastLemmInflectCore":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        _ensure_lemminflect_available()
        from lemminflect.core.Lemmatizer import Lemmatizer as _CoreLI  # type: ignore
        from lemminflect.core.LexicalUtils import applyCapsStyle, getCapsStyle  # type: ignore

        self._apply_caps = applyCapsStyle
        self._get_caps = getCapsStyle

        li = _CoreLI()
        raw_dict = li._getLemmaDict()
        raw_over = li._getOverridesDict()

        # Pre-merge base dictionary and overrides once to eliminate per-lookup copy.deepcopy calls.
        merged: Dict[str, Dict[str, Tuple[str, ...]]] = {w: dict(d) for w, d in raw_dict.items()}
        for w, d in raw_over.items():
            if w in merged:
                merged[w].update(d)
            else:
                merged[w] = dict(d)
        self._merged_dict = merged
        self._oov_engine = li._getOOVLemmatizer()

        # Base lexicon extracted purely from LemmInflect's own lemma tables.
        li_base: Dict[str, Set[str]] = {"V": set(), "N": set(), "A": set()}
        for d in merged.values():
            for upos, vals in d.items():
                pk = _UPOS_TO_POS_KEY.get(upos)
                if pk is not None:
                    li_base[pk].update(val.lower() for val in vals)
        self._base_lex_li: Dict[str, Set[str]] = li_base
        self._base_lex_wn: Optional[Dict[str, Set[str]]] = None
        self._all_words_wn: Optional[Set[str]] = None
        self._wn_lock = threading.Lock()

    @staticmethod
    def _load_wordnet_lemmas_lightweight() -> Optional[Dict[str, Set[str]]]:
        """Reads WordNet index files directly from disk or zip without importing heavy NLTK modules."""
        import sys

        file_map = (
            ("index.verb", "V"),
            ("index.noun", "N"),
            ("index.adj", "A"),
            ("index.adv", "A"),
        )

        def _scan_root(root: Path) -> Optional[Dict[str, Set[str]]]:
            wn_dir = root / "corpora" / "wordnet"
            if (wn_dir / "index.noun").is_file() and (wn_dir / "index.verb").is_file():
                parsed: Dict[str, Set[str]] = {"V": set(), "N": set(), "A": set()}
                for fname, pk in file_map:
                    fpath = wn_dir / fname
                    if not fpath.is_file():
                        continue
                    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            if not line or line.startswith(" "):
                                continue
                            lemma = line.split(" ", 1)[0].strip()
                            if lemma:
                                parsed[pk].add(lemma)
                return parsed

            wn_zip = root / "corpora" / "wordnet.zip"
            if wn_zip.is_file():
                try:
                    with zipfile.ZipFile(wn_zip, "r") as zf:
                        names = set(zf.namelist())
                        if "wordnet/index.noun" in names and "wordnet/index.verb" in names:
                            parsed = {"V": set(), "N": set(), "A": set()}
                            for fname, pk in file_map:
                                zname = f"wordnet/{fname}"
                                if zname not in names:
                                    continue
                                data = zf.read(zname).decode("utf-8", errors="replace")
                                for line in data.splitlines():
                                    if not line or line.startswith(" "):
                                        continue
                                    lemma = line.split(" ", 1)[0].strip()
                                    if lemma:
                                        parsed[pk].add(lemma)
                            return parsed
                except Exception:
                    return None
            return None

        seen_roots: Set[str] = set()

        def _try_candidate(candidate: str) -> Optional[Dict[str, Set[str]]]:
            cleaned = (candidate or "").strip()
            if not cleaned:
                return None
            norm = os.path.normcase(os.path.abspath(cleaned))
            if norm in seen_roots:
                return None
            seen_roots.add(norm)
            return _scan_root(Path(cleaned))

        # 1. Check lightweight env/standard locations before importing nltk (which pulls scipy/heavy packages)
        std_candidates: List[str] = list(os.environ.get("NLTK_DATA", "").split(os.pathsep))
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            std_candidates.append(str(Path(meipass) / "nltk_data"))
        std_candidates.extend(
            [
                str(Path.home() / "nltk_data"),
                str(Path(sys.prefix) / "nltk_data"),
                str(Path(sys.prefix) / "share" / "nltk_data"),
                str(Path(sys.base_prefix) / "nltk_data"),
            ]
        )
        for cand in std_candidates:
            res = _try_candidate(cand)
            if res is not None:
                return res

        # 2. Fall back to nltk.data.path only if none of the standard paths matched
        try:
            import nltk.data  # type: ignore

            for item in nltk.data.path:
                res = _try_candidate(str(item))
                if res is not None:
                    return res
        except Exception:
            pass
        return None

    def _get_lexicon(self, use_wn: bool) -> Dict[str, Set[str]]:
        if not use_wn:
            return self._base_lex_li
        if self._base_lex_wn is not None:
            return self._base_lex_wn
        with self._wn_lock:
            if self._base_lex_wn is not None:
                return self._base_lex_wn
            wn_lex = {k: set(v) for k, v in self._base_lex_li.items()}
            light = self._load_wordnet_lemmas_lightweight()
            if light is not None:
                for k, vals in light.items():
                    wn_lex[k].update(vals)
            else:
                try:
                    from nltk.corpus import wordnet as wn  # type: ignore

                    wn_lex["V"].update(wn.all_lemma_names("v"))
                    wn_lex["N"].update(wn.all_lemma_names("n"))
                    wn_lex["A"].update(wn.all_lemma_names("a"))
                    wn_lex["A"].update(wn.all_lemma_names("s"))
                    wn_lex["A"].update(wn.all_lemma_names("r"))
                except (ImportError, LookupError):
                    pass
            self._base_lex_wn = wn_lex
            self._all_words_wn = wn_lex["N"] | wn_lex["V"] | wn_lex["A"]
            return self._base_lex_wn

    def _get_all_words_wn(self, use_wn: bool) -> Set[str]:
        """Returns the cached union of base lemmas across N/V/A for cross-POS validation."""
        if not use_wn:
            lex = self._base_lex_li
            return lex["N"] | lex["V"] | lex["A"]
        self._get_lexicon(True)
        assert self._all_words_wn is not None
        return self._all_words_wn

    def lookup_dict_only(self, word_lower: str, upos: str) -> Optional[str]:
        """Looks up a lowercase token in the merged LemmInflect dictionary without OOV rules."""
        key = word_lower.capitalize() if upos == "PROPN" else word_lower
        target_upos = "NOUN" if upos == "PROPN" else upos
        entry = self._merged_dict.get(key)
        if entry is None:
            return None
        vals = entry.get(target_upos)
        return vals[0] if vals else None

    @staticmethod
    def _build_oov_candidates(word_lower: str, pk: str, cross_pos: bool = False) -> List[str]:
        """Builds ordered morphological stem candidates for an OOV token in a target POS key."""
        cands: List[str] = []
        if pk == "A":
            if word_lower.endswith("ier") and len(word_lower) > 5:
                cands.append(word_lower[:-3] + "y")
            elif word_lower.endswith("iest") and len(word_lower) > 6:
                cands.append(word_lower[:-4] + "y")
            for suf in ("er", "est"):
                if word_lower.endswith(suf) and len(word_lower) > len(suf) + 2:
                    stem = word_lower[: -len(suf)]
                    if len(stem) >= 2 and stem[-1] == stem[-2]:
                        cands.append(stem[:-1])
                    cands.append(stem + "e")
                    cands.append(stem)
        elif pk == "N":
            if word_lower.endswith("ves") and len(word_lower) > 4:
                cands.append(word_lower[:-3] + "f")
                cands.append(word_lower[:-3] + "fe")
            if word_lower.endswith("ses") and len(word_lower) > 5:
                cands.append(word_lower[:-2] + "is")
            if word_lower.endswith("sisses") and len(word_lower) > 7:
                cands.append(word_lower[:-3])
            if word_lower.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word_lower) > 4:
                cands.append(word_lower[:-2])
                if word_lower.endswith(("sses", "zzes")) and len(word_lower) > 5:
                    cands.append(word_lower[:-3])
            if word_lower.endswith("ies") and len(word_lower) > 4:
                cands.append(word_lower[:-3] + "y")
                cands.append(word_lower[:-1])
            if word_lower.endswith("es") and len(word_lower) > 4:
                cands.append(word_lower[:-1])
                cands.append(word_lower[:-2])
            if word_lower.endswith("s") and not word_lower.endswith("ss") and len(word_lower) > 3:
                cands.append(word_lower[:-1])
            if word_lower.endswith("men") and len(word_lower) > 4:
                cands.append(word_lower[:-3] + "man")
            if len(word_lower) > 4:
                if word_lower.endswith("ae"):
                    cands.append(word_lower[:-1])
                elif word_lower.endswith("eaux") and len(word_lower) > 5:
                    cands.append(word_lower[:-1])
                elif word_lower.endswith("ices") and len(word_lower) > 5:
                    cands.append(word_lower[:-4] + "ex")
                    cands.append(word_lower[:-4] + "ix")
                elif word_lower.endswith("i"):
                    cands.append(word_lower[:-1] + "us")
                    cands.append(word_lower[:-1] + "o")
                elif word_lower.endswith("a"):
                    cands.append(word_lower[:-1] + "um")
                    cands.append(word_lower[:-1] + "on")
        elif pk == "V":
            if word_lower.endswith("ying") and len(word_lower) > 5:
                cands.append(word_lower[:-4] + "ie")
            elif word_lower.endswith("ied") and len(word_lower) > 4:
                cands.append(word_lower[:-3] + "y")
                cands.append(word_lower[:-1])
            elif word_lower.endswith("ies") and len(word_lower) > 4:
                cands.append(word_lower[:-3] + "y")
                cands.append(word_lower[:-1])
            if word_lower.endswith("ing") and len(word_lower) > 5:
                stem = word_lower[:-3]
                if stem.endswith("ck") and len(stem) > 3:
                    cands.append(stem[:-1])
                if not cross_pos:
                    cands.append(stem + "e")
                if len(stem) >= 2 and stem[-1] == stem[-2]:
                    cands.append(stem[:-1])
                cands.append(stem)
                if cross_pos:
                    cands.append(stem + "e")
            elif word_lower.endswith("ed") and len(word_lower) > 4:
                stem = word_lower[:-2]
                if stem.endswith("ck") and len(stem) > 3:
                    cands.append(stem[:-1])
                if not cross_pos:
                    cands.append(stem + "e")
                if len(stem) >= 2 and stem[-1] == stem[-2]:
                    cands.append(stem[:-1])
                cands.append(stem)
                if cross_pos:
                    cands.append(stem + "e")
            elif word_lower.endswith("es") and len(word_lower) > 4:
                cands.append(word_lower[:-1])
                cands.append(word_lower[:-2])
                if word_lower.endswith(("sses", "zzes")) and len(word_lower) > 5:
                    cands.append(word_lower[:-3])
            elif word_lower.endswith("s") and not word_lower.endswith("ss") and len(word_lower) > 3:
                cands.append(word_lower[:-1])
        return cands

    @staticmethod
    def _dedouble_oov_stem(stem: str, li_cand: str) -> Optional[str]:
        """Strips spurious doubled final consonants produced by OOV suffix stripping."""
        if len(stem) < 4 or stem[-1] != stem[-2] or li_cand not in {stem, stem + "e"}:
            return None
        if stem[-1] in _DOUBLE_CONSONANTS:
            return stem[:-1]
        if stem[-1] == "l" and len(stem) >= 5 and stem[-3] in "aeiou" and stem[-4] in "aeiu":
            return stem[:-1]
        return None

    @classmethod
    def _oov_orthographic_fallback(cls, word_lower: str, pk: str, li_cand: str) -> str:
        """Applies general English spelling repair when neither li_cand nor stems appear in base lexicons."""
        if pk == "N":
            if word_lower.endswith("men") and len(word_lower) >= 5 and li_cand == word_lower:
                return word_lower[:-3] + "man"
            if word_lower.endswith("ases") and len(word_lower) > 6 and li_cand.endswith(("is", "y")):
                return word_lower[:-1]
            if (
                word_lower.endswith("s")
                and not word_lower.endswith(("ies", "ses", "es", "ys"))
                and li_cand.endswith("y")
            ):
                return word_lower[:-1]
            if _NON_VOWEL_OES_RE.search(word_lower) and len(word_lower) > 5:
                return word_lower[:-2]
            if len(word_lower) > 5 and li_cand.endswith("e") and (
                word_lower.endswith(("sises", "xes", "zes", "ches", "shes"))
                or _NON_VOWEL_SES_RE.search(word_lower)
            ):
                return word_lower[:-2]
        elif pk == "V":
            if word_lower.endswith("eed") and len(word_lower) > 5 and li_cand.endswith(("eed", "ee")):
                return word_lower[:-2]
            if _NON_VOWEL_OES_RE.search(word_lower) and len(word_lower) > 5:
                return word_lower[:-2]
            if word_lower.endswith(("ed", "ing")):
                stem = word_lower[:-2] if word_lower.endswith("ed") else word_lower[:-3]
                dedoubled = cls._dedouble_oov_stem(stem, li_cand)
                if dedoubled is not None:
                    return dedoubled
            if word_lower.endswith(("ises", "izes", "ates")) and len(word_lower) > 5:
                return word_lower[:-1]
        elif pk == "A":
            if word_lower.endswith(("er", "est")):
                stem = word_lower[:-2] if word_lower.endswith("er") else word_lower[:-3]
                dedoubled = cls._dedouble_oov_stem(stem, li_cand)
                if dedoubled is not None:
                    return dedoubled
            if word_lower.endswith(("liker", "likest")) and len(word_lower) > 7:
                return word_lower[:-1] if word_lower.endswith("r") else word_lower[:-2]
        return li_cand

    def oov_orthographic_verify(self, word_lower: str, upos: str, li_cand: str, use_wn: bool = True) -> str:
        """Applies general English orthographic recovery when an OOV stem is absent from base lexicons."""
        pk = _UPOS_TO_POS_KEY.get(upos)
        if pk is None:
            return li_cand
        lex = self._get_lexicon(use_wn)[pk]
        if li_cand in lex:
            return li_cand

        cands = self._build_oov_candidates(word_lower, pk, cross_pos=False)
        for cand in cands:
            if cand in lex:
                return cand

        all_wn = self._get_all_words_wn(use_wn)
        if pk == "A" and word_lower in all_wn:
            return word_lower
        if pk in {"A", "V"} and li_cand not in all_wn:
            cross_cands = cands if pk == "A" else self._build_oov_candidates(word_lower, pk, cross_pos=True)
            for cand in cross_cands:
                if cand in all_wn:
                    return cand

        if li_cand not in all_wn:
            return self._oov_orthographic_fallback(word_lower, pk, li_cand)
        return li_cand

    @lru_cache(maxsize=1_000_000)
    def lemmatize_lower_cached(
        self,
        word_lower: str,
        upos: str,
        lemmatize_oov: bool = True,
        verify_oov: bool = True,
        use_wn: bool = True,
    ) -> str:
        """Cached fast lemmatization on lowercase input with optional lexicon-verified OOV repair."""
        hit = self.lookup_dict_only(word_lower, upos)
        if hit is not None:
            return hit
        if not lemmatize_oov:
            return word_lower
        cand = self._oov_engine.lemmatize(word_lower, upos)
        if not cand:
            return word_lower
        if verify_oov:
            return self.oov_orthographic_verify(word_lower, upos, cand, use_wn=use_wn)
        return cand

    def lemmatize(
        self,
        word: str,
        upos: str,
        *,
        lemmatize_oov: bool = True,
        verify_oov: bool = True,
        use_wn: bool = True,
    ) -> str:
        """Lemmatizes a word-UPOS pair while preserving the original casing style when needed."""
        if not word:
            return ""
        if word.islower():
            return self.lemmatize_lower_cached(
                word,
                upos,
                lemmatize_oov=lemmatize_oov,
                verify_oov=verify_oov,
                use_wn=use_wn,
            )
        caps = self._get_caps(word)
        res = self.lemmatize_lower_cached(
            word.lower(),
            upos,
            lemmatize_oov=lemmatize_oov,
            verify_oov=verify_oov,
            use_wn=use_wn,
        )
        return self._apply_caps(res, caps)


@lru_cache(maxsize=1_000_000)
def _lemma_cached(word: str, upos: str) -> str:
    """Backwards-compatible cached lemma helper backed by _FastLemmInflectCore."""
    if not word:
        return ""
    return _FastLemmInflectCore.get().lemmatize(word, upos)


class LemmInflectPTB:
    """LemmInflect-PTB: Penn Treebank Morphology-Gated LemmInflect with Lexicon-Verified OOV Resolution."""

    def __init__(
        self,
        model: str = "en_core_web_sm",
        *,
        preserve_token_alignment: bool = False,
        normalize_ud_determiners: bool = True,
        handle_title_nnps: bool = True,
        verify_oov: bool = True,
        use_wordnet_oov_lexicon: bool = True,
        batch_size: int = 256,
    ) -> None:
        """Initializes LemmInflect-PTB with a lean POS tagger (spaCy tok2vec+tagger or NLTK fallback)."""
        self._core = _FastLemmInflectCore.get()
        self._protected_words_lower: Set[str] = set()
        self._preserve_token_alignment = bool(preserve_token_alignment)
        self._normalize_ud_determiners = bool(normalize_ud_determiners)
        self._handle_title_nnps = bool(handle_title_nnps)
        self._verify_oov = bool(verify_oov)
        self._use_wordnet_oov_lexicon = bool(use_wordnet_oov_lexicon)
        self._batch_size = max(1, int(batch_size))
        self._tagger_kind: str
        self._nlp = None

        # Tier 0 (Lean POS Tagger): only tok2vec + tagger are needed for Penn Treebank tags.
        try:
            import spacy  # type: ignore

            self._nlp = spacy.load(
                model,
                disable=["ner", "parser", "attribute_ruler", "lemmatizer"],
            )
            self._tagger_kind = "spacy"
        except Exception:
            try:
                import nltk  # type: ignore
                from nltk import pos_tag  # noqa: F401

                self._tagger_kind = "nltk"
            except Exception as exc:
                raise RuntimeError(
                    "POS tagging is required for lemmatization but neither spaCy nor NLTK is available."
                ) from exc

    def set_known_words(self, words: Iterable[str], *, append: bool = True) -> None:
        """Sets protected words exempt from lemmatization, appending or replacing the existing set."""
        incoming = {str(w).lower() for w in (words or []) if w and str(w).strip()}
        if not incoming:
            return None
        if append:
            self._protected_words_lower.update(incoming)
        else:
            self._protected_words_lower = set(incoming)
        return None

    def _should_preserve(self, token: str) -> bool:
        """Returns True if token is in the protected-word lexicon."""
        return token.lower() in self._protected_words_lower

    def _resolve_apos_s(self, prev_tag: str, tag: str, next_tag: str) -> Optional[str]:
        """Disambiguates possessive vs verbal clitic \"'s\" using adjacent PTB tags (parser-free)."""
        is_possessive = tag == "POS" or (
            tag != "VBZ"
            and prev_tag in _NOMINAL_PTB_TAGS
            and next_tag in _NOMINAL_OR_MOD_PTB_TAGS
        )
        if is_possessive:
            return "'s" if self._preserve_token_alignment else None
        if next_tag == "VBN":
            return "have"
        return "be"

    def _route_token(self, text: str, tag: str, prev_tag: str = "", next_tag: str = "") -> Optional[str]:
        """Routes a single token through Tier 1 (closed-class/orthographic) and Tier 2-3 (PTB-gated LemmInflect)."""
        if not text:
            return None

        # Tier 1: Punctuation & Unicode quote canonicalization
        if tag in _PUNCT_PTB_TAGS:
            return _PUNCT_NORM_MAP.get(text, text)

        # Normalize typographic single apostrophes so clitics and contractions resolve consistently
        norm = text.replace("\u2019", "'").replace("\u2018", "'")
        low = norm.lower()

        # Contraction/possessive "'s" and bare possessive "'"
        if low == "'s":
            return self._resolve_apos_s(prev_tag, tag, next_tag)
        if norm == "'" and tag == "POS":
            return "'s" if self._preserve_token_alignment else None

        # Protected words take precedence before morphological inflection rules.
        if self._should_preserve(text):
            return text

        # Tier 1: Modal auxiliaries (preserve modal stems while normalizing clitics)
        if tag == "MD":
            return _MODAL_CLITIC_MAP.get(low, low)

        # Tier 1: Pronouns (objective/interrogative -> canonical nominative lemma)
        if tag in {"PRP", "WP"} and low in _PRONOUN_LEMMA_MAP:
            return _PRONOUN_LEMMA_MAP[low]

        # Tier 1: Negative / infinitive particles (tolerate noisy tags on unambiguous n't/'nt)
        if low in {"n't", "'nt"} or (low == "nt" and tag in {"RB", "PART", "TO"} and norm.islower()):
            return "not"
        if tag in {"RB", "PART", "TO"} and low in {"na", "ta"}:
            return "to"

        # Tier 1: Determiner normalization
        if self._normalize_ud_determiners and tag == "DT" and low in _DET_LEMMA_MAP:
            return _DET_LEMMA_MAP[low]

        # Tier 1: Clitic forms
        if low == "'d":
            return "have" if next_tag == "VBN" else "would"
        if low in _CLITIC_LEMMA_MAP:
            return _CLITIC_LEMMA_MAP[low]
        if low == "s" and tag in {"VBZ", "VBP"}:
            return "be"
        if tag.startswith("V") and low in _VERBAL_CLITIC_MAP:
            return _VERBAL_CLITIC_MAP[low]

        # Tier 1: Thousands-grouped ASCII numbers canonicalization
        if tag == "CD" and "," in norm and _THOUSANDS_NUM_RE.fullmatch(norm):
            return norm.replace(",", "")

        # Tier 2 & 3 lookup setup
        upos = _INFLECTED_PTB_TO_UPOS.get(tag)

        # Inflected alphabetic hyphenated compounds:
        # - NNS plural compounds (semi-finals -> semi-final, after-effects -> after-effect)
        # - Productive verbal prefixes (co-starring -> co-star, re-elected -> re-elect)
        # Preserves adjectival/phrasal modifiers like London-based or across-the-water.
        if upos is not None and "-" in norm:
            parts = norm.split("-")
            if len(parts) >= 2 and all(part.isalpha() for part in parts):
                allow_hyph = tag == "NNS" or (
                    len(parts) == 2 and parts[0].lower() in _HYPH_VERB_PREFIXES
                )
                if allow_hyph:
                    tail = parts[-1]
                    tail_low = tail.lower()
                    if tail[0].isupper():
                        dict_hit = self._core.lookup_dict_only(tail_low, upos)
                        tail_lem = dict_hit if dict_hit else tail_low
                    else:
                        tail_lem = self._core.lemmatize_lower_cached(
                            tail_low,
                            upos,
                            lemmatize_oov=True,
                            verify_oov=self._verify_oov,
                            use_wn=self._use_wordnet_oov_lexicon,
                        )
                    return "-".join([p.lower() for p in parts[:-1]] + [tail_lem])
                return low

        # Tier 1: Non-alphabetic safety guard (URLs, numbers, symbols, abbreviations, mixed hyphens)
        if not norm.isalpha():
            return low

        # Tier 2 & 3: PTB-gated LemmInflect core + lexicon-verified OOV recovery
        if upos is not None:
            if upos in {"ADJ", "ADV"} and low in _UD_QUANTIFIER_KEEP:
                return low
            if len(text) <= 2 and text.isupper():
                return low
            if upos == "NOUN" and len(text) >= 3 and text[:-1].isupper() and text.endswith("s"):
                return text[:-1].lower()
            return self._core.lemmatize_lower_cached(
                low,
                upos,
                lemmatize_oov=True,
                verify_oov=self._verify_oov,
                use_wn=self._use_wordnet_oov_lexicon,
            )

        # Safe dictionary- & lexicon-verified repair for title-cased proper/common plurals tagged NNPS
        if self._handle_title_nnps and tag == "NNPS" and text.istitle() and len(text) > 3:
            propn_hit = self._core.lookup_dict_only(low, "PROPN")
            if propn_hit and propn_hit != text and propn_hit != low:
                return propn_hit
            dict_hit = self._core.lookup_dict_only(low, "NOUN")
            if dict_hit and dict_hit != low:
                return dict_hit
            if low.endswith("s"):
                wn_hit = self._core.lemmatize_lower_cached(
                    low,
                    "NOUN",
                    lemmatize_oov=True,
                    verify_oov=self._verify_oov,
                    use_wn=self._use_wordnet_oov_lexicon,
                )
                if wn_hit != low and wn_hit in self._core._get_lexicon(self._use_wordnet_oov_lexicon)["N"]:
                    return wn_hit

        # Base forms (NN, VB, JJ, RB, NNP, etc.): preserve NNP casing, lowercase regular base tokens.
        return text if tag == "NNP" else low

    def _process_tagged_sequence(self, pairs: Sequence[Tuple[str, str]]) -> List[str]:
        """Processes a sequence of (token_text, ptb_tag) pairs through the PTB router."""
        n = len(pairs)
        out: List[str] = []
        for idx, (text, tag) in enumerate(pairs):
            if not text:
                continue
            prev_tag = pairs[idx - 1][1] if idx > 0 else ""
            next_tag = pairs[idx + 1][1] if idx + 1 < n else ""
            resolved = self._route_token(text, tag, prev_tag, next_tag)
            if resolved:
                out.append(resolved)
        return out

    def _process_spacy_doc(self, doc) -> List[str]:
        """Processes a POS-tagged spaCy Doc through the PTB-gated router."""
        pairs = [(t.text, t.tag_) for t in doc]
        return self._process_tagged_sequence(pairs)

    def _pos_tag_spacy(self, tokens: Sequence[str]) -> List[Tuple[str, str]]:
        """Performs lean Penn Treebank POS tagging using spaCy tok2vec+tagger."""
        assert self._nlp is not None
        from spacy.tokens import Doc  # type: ignore

        doc = Doc(self._nlp.vocab, words=list(tokens))
        for _, proc in self._nlp.pipeline:
            doc = proc(doc)
        return [(t.text, t.tag_) for t in doc]

    def _pos_tag_nltk(self, tokens: Sequence[str]) -> List[Tuple[str, str]]:
        """Performs Penn Treebank POS tagging using NLTK as a fallback when spaCy is unavailable."""
        from nltk import pos_tag  # type: ignore

        return list(pos_tag(list(tokens)))

    def lemmatize_word(self, word: str) -> str:
        """Lemmatizes a single word via lean PTB tagging and LemmInflect-PTB routing."""
        if not word:
            return ""
        if self._should_preserve(word):
            return word
        pairs = self._pos_tag_spacy([word]) if self._tagger_kind == "spacy" else self._pos_tag_nltk([word])
        res = self._process_tagged_sequence(pairs)
        return res[0] if res else word

    def lemmatize_text(self, text: str) -> str:
        """Lemmatizes a whitespace-delimited text string and returns the rejoined output."""
        if not text:
            return ""
        tokens = text.split()
        lemmas = self.lemmatize_documents([tokens])[0]
        return " ".join(lemmas)

    def lemmatize_documents(self, documents: Sequence[Sequence[str]]) -> List[List[str]]:
        """Lemmatizes a sequence of pre-tokenized documents using streamed batching."""
        if not documents:
            return []
        if self._tagger_kind == "spacy":
            return self._lemmatize_spacy_batch(documents)
        return self._lemmatize_nltk_serial(documents)

    def _lemmatize_spacy_batch(self, documents: Sequence[Sequence[str]]) -> List[List[str]]:
        """Batch-processes documents in bounded chunks through the lean spaCy POS tagger."""
        assert self._nlp is not None
        from spacy.tokens import Doc  # type: ignore

        nlp = self._nlp
        out: List[List[str]] = [[] for _ in documents]
        non_empty = [(i, tokens) for i, tokens in enumerate(documents) if tokens]
        if not non_empty:
            return out

        batch_sz = self._batch_size
        for start in range(0, len(non_empty), batch_sz):
            chunk = non_empty[start : start + batch_sz]
            spacy_docs = [Doc(nlp.vocab, words=list(tokens)) for _, tokens in chunk]
            for _, proc in nlp.pipeline:
                spacy_docs = list(proc.pipe(spacy_docs, batch_size=batch_sz))
            for (orig_idx, _), doc in zip(chunk, spacy_docs):
                out[orig_idx] = self._process_spacy_doc(doc)
        return out

    def _lemmatize_nltk_serial(self, documents: Sequence[Sequence[str]]) -> List[List[str]]:
        """Lemmatizes documents using NLTK Penn Treebank tagging when spaCy is unavailable."""
        from nltk import pos_tag_sents  # type: ignore

        non_empty_indices = [i for i, toks in enumerate(documents) if toks]
        out: List[List[str]] = [[] for _ in documents]
        if not non_empty_indices:
            return out
        tagged_batches = pos_tag_sents([list(documents[i]) for i in non_empty_indices])
        for orig_idx, tagged in zip(non_empty_indices, tagged_batches):
            out[orig_idx] = self._process_tagged_sequence(tagged)
        return out


# Backwards-compatible alias
Lemmatizer = LemmInflectPTB

__all__ = ["LemmInflectPTB", "Lemmatizer", "_lemma_cached", "_FastLemmInflectCore"]
