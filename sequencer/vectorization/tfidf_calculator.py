from __future__ import annotations

from collections import Counter
from typing import Dict, List, Mapping, Sequence

from ..encoding.vocabulary import Vocabulary
from .idf_formula import IDFFormula
from .tf_formula import TFFormula


class TFIDFCalculator:
    """Computes TF, IDF, and TF-IDF values with formula-pluggable caching."""

    def __init__(self) -> None:
        """Initializes an unfitted calculator with empty caches."""
        self._vocabulary: Vocabulary | None = None
        self._vocabulary_index: Dict[str, int] = {}
        self._tf_cache: Dict[TFFormula, List[Dict[int, float]]] = {}
        self._idf_cache: Dict[IDFFormula, Dict[int, float]] = {}
        self._document_term_counts: List[Counter[str]] = []
        self._document_total_terms: List[int] = []
        self._document_max_term_counts: List[int] = []
        self._document_frequencies: Counter[str] = Counter()
        self._total_documents: int = 0
        self._max_document_frequency: int = 0

    def fit(self, tokenized_documents: Sequence[Sequence[str]], vocabulary: Vocabulary) -> None:
        """Fits the calculator from tokenized documents and a shared vocabulary."""
        self._reset()
        self._vocabulary = vocabulary
        self._total_documents = len(tokenized_documents)
        if self._total_documents == 0:
            return

        self._build_vocabulary_index()
        self._collect_document_statistics(tokenized_documents)
        print(
            "TF-IDF Calculator initialised:\n"
            f"  Vocabulary size: {self.get_vocabulary_size()}\n"
            f"  Total documents: {self._total_documents}\n"
            "  TF/IDF values computed lazily on demand"
        )

    def fit_from_counters(
        self,
        term_counters: Sequence[Mapping[str, int]],
        vocabulary: Vocabulary,
        document_frequencies: Mapping[str, int],
        total_terms: Sequence[int],
        max_term_counts: Sequence[int],
    ) -> None:
        """Fits the calculator from precomputed corpus statistics."""
        self._reset()
        self._vocabulary = vocabulary
        self._total_documents = len(term_counters)
        if self._total_documents == 0:
            return

        self._build_vocabulary_index()
        self._document_term_counts = [Counter(counter) for counter in term_counters]
        self._document_total_terms = list(total_terms)
        self._document_max_term_counts = list(max_term_counts)
        self._document_frequencies = Counter(document_frequencies)
        self._max_document_frequency = max(self._document_frequencies.values(), default=0)

        print(
            "TF-IDF Calculator initialised:\n"
            f"  Vocabulary size: {self.get_vocabulary_size()}\n"
            f"  Total documents: {self._total_documents}\n"
            "  TF/IDF values computed lazily on demand"
        )

    def _reset(self) -> None:
        """Invalidates all fitted corpus statistics and formula caches to prepare for a new fit cycle."""
        self._vocabulary = None
        self._vocabulary_index = {}
        self._tf_cache = {}
        self._idf_cache = {}
        self._document_term_counts = []
        self._document_total_terms = []
        self._document_max_term_counts = []
        self._document_frequencies = Counter()
        self._total_documents = 0
        self._max_document_frequency = 0

    def _build_vocabulary_index(self) -> None:
        """Constructs a token-to-integer index map derived from the vocabulary's token assignment order for O(1) lookups."""
        if not self._vocabulary:
            return
        self._vocabulary_index = {
            token: idx for idx, token in enumerate(self._vocabulary.get_all_tokens())
        }

    def _collect_document_statistics(self, tokenized_documents: Sequence[Sequence[str]]) -> None:
        """Computes per-document term counts, document totals, max frequencies, and corpus-wide document frequencies from raw tokenised documents."""
        for tokens in tokenized_documents:
            term_counts = Counter(tokens)
            self._document_term_counts.append(term_counts)
            self._document_total_terms.append(len(tokens))
            max_count = max(term_counts.values(), default=0)
            self._document_max_term_counts.append(max_count)

            unique_tokens = set(term_counts.keys())
            for token in unique_tokens:
                self._document_frequencies[token] += 1
                self._max_document_frequency = max(
                    self._max_document_frequency, self._document_frequencies[token]
                )

    def _ensure_tf_vectors(self, tf_formula: TFFormula) -> None:
        """Ensures TF vectors are computed and cached for the requested TF formula."""
        if tf_formula in self._tf_cache:
            return
        tf_vectors: List[Dict[int, float]] = []
        for doc_index, term_counts in enumerate(self._document_term_counts):
            total_terms = self._document_total_terms[doc_index]
            max_term_count = self._document_max_term_counts[doc_index]
            if not term_counts:
                tf_vectors.append({})
                continue
            tf_vector: Dict[int, float] = {}
            for token, count in term_counts.items():
                token_index = self._vocabulary_index.get(token)
                if token_index is None:
                    continue
                tf_value = tf_formula.calculate(count, total_terms, max_term_count)
                tf_vector[token_index] = tf_value
            tf_vectors.append(tf_vector)
        self._tf_cache[tf_formula] = tf_vectors

    def _ensure_idf_vector(self, idf_formula: IDFFormula) -> None:
        """Ensures the IDF vector is computed and cached for the requested formula."""
        if idf_formula in self._idf_cache:
            return
        if not self._vocabulary:
            self._idf_cache[idf_formula] = {}
            return
        idf_vector: Dict[int, float] = {}
        for token in self._vocabulary.get_all_tokens():
            token_index = self._vocabulary_index.get(token)
            if token_index is None:
                continue
            document_frequency = self._document_frequencies.get(token, 0)
            idf_value = idf_formula.calculate(
                self._total_documents, document_frequency, self._max_document_frequency
            )
            idf_vector[token_index] = idf_value
        self._idf_cache[idf_formula] = idf_vector

    def get_tf(self, document_index: int, term_index: int, tf_formula: TFFormula) -> float:
        """Return TF value for a term id in a specific document."""
        self._ensure_tf_vectors(tf_formula)
        vectors = self._tf_cache.get(tf_formula)
        if not vectors or document_index >= len(vectors):
            return 0.0
        return vectors[document_index].get(term_index, 0.0)
    
    def get_tf_by_token(self, document_index: int, token: str, tf_formula: TFFormula) -> float:
        """Return TF value addressed by token string instead of integer id."""
        token_index = self._vocabulary_index.get(token, -1)
        if token_index < 0:
            return 0.0
        return self.get_tf(document_index, token_index, tf_formula)

    def get_idf(self, term_index: int, idf_formula: IDFFormula) -> float:
        """Return IDF value for a term id under a chosen IDF formula."""
        self._ensure_idf_vector(idf_formula)
        idf_vector = self._idf_cache.get(idf_formula)
        if not idf_vector:
            return 0.0
        return idf_vector.get(term_index, 0.0)
    
    def get_idf_by_token(self, token: str, idf_formula: IDFFormula) -> float:
        """Return IDF value addressed by token string instead of integer id."""
        token_index = self._vocabulary_index.get(token, -1)
        if token_index < 0:
            return 0.0
        return self.get_idf(token_index, idf_formula)

    def get_tfidf(
        self,
        document_index: int,
        term_index: int,
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
    ) -> float:
        """Return TF-IDF for a document/term pair under selected formulas."""
        return self.get_tf(document_index, term_index, tf_formula) * self.get_idf(
            term_index, idf_formula
        )

    def get_tf_vector(self, document_index: int, tf_formula: TFFormula) -> Dict[int, float]:
        """Return a sparse TF vector for one document: `term_index -> tf`."""
        self._ensure_tf_vectors(tf_formula)
        vectors = self._tf_cache.get(tf_formula)
        if not vectors or document_index >= len(vectors):
            return {}
        return dict(vectors[document_index])

    def get_idf_vector(self, idf_formula: IDFFormula) -> Dict[int, float]:
        """Return a sparse IDF vector for the corpus: `term_index -> idf`."""
        self._ensure_idf_vector(idf_formula)
        return dict(self._idf_cache.get(idf_formula, {}))

    def get_all_tf_vectors_for_document(
        self, document_index: int
    ) -> Dict[TFFormula, Dict[int, float]]:
        """Return TF vectors for all TF formulas for a single document."""
        return {formula: self.get_tf_vector(document_index, formula) for formula in TFFormula}

    def get_all_idf_vectors(self) -> Dict[IDFFormula, Dict[int, float]]:
        """Return IDF vectors for all IDF formulas."""
        return {formula: self.get_idf_vector(formula) for formula in IDFFormula}

    def calculate_tfidf_vector(
        self, document_index: int, tf_formula: TFFormula, idf_formula: IDFFormula
    ) -> Dict[int, float]:
        """Computes a TF-IDF vector for one document under the chosen formulas."""
        tf_vector = self.get_tf_vector(document_index, tf_formula)
        idf_vector = self.get_idf_vector(idf_formula)
        return {
            term_index: tf_value * idf_vector.get(term_index, 0.0)
            for term_index, tf_value in tf_vector.items()
        }

    def get_vocabulary(self) -> List[str]:
        """Return the vocabulary tokens in id-assignment order."""
        if not self._vocabulary:
            return []
        return list(self._vocabulary.get_all_tokens())

    def get_vocabulary_size(self) -> int:
        """Return vocabulary size (including reserved tokens)."""
        if not self._vocabulary:
            return 0
        return self._vocabulary.get_size()

    def get_total_documents(self) -> int:
        """Return the number of documents in the fitted corpus."""
        return self._total_documents

    def get_token(self, index: int) -> str | None:
        """Return token string for a term index, or None if unavailable."""
        if not self._vocabulary:
            return None
        if 0 <= index < self._vocabulary.get_size():
            return self._vocabulary.get_token(index)
        return None

    def get_token_index(self, token: str) -> int:
        """Return integer index for a token string, or -1 if unknown."""
        return self._vocabulary_index.get(token, -1)

    def get_document_frequency(self, token_or_index: int | str) -> int:
        """Return document frequency for a token (by string or by index)."""
        if isinstance(token_or_index, int):
            token = self.get_token(token_or_index)
            return self._document_frequencies.get(token, 0) if token else 0
        return self._document_frequencies.get(token_or_index, 0)

    def get_term_count(self, document_index: int, token: str) -> int:
        """Return raw term count for a token in a given document."""
        if document_index < 0 or document_index >= len(self._document_term_counts):
            return 0
        return self._document_term_counts[document_index].get(token, 0)

    def get_total_terms_in_document(self, document_index: int) -> int:
        """Return total number of tokens in the specified document."""
        if document_index < 0 or document_index >= len(self._document_total_terms):
            return 0
        return self._document_total_terms[document_index]

    def get_max_term_count_in_document(self, document_index: int) -> int:
        """Return the maximum single-token frequency within the document."""
        if document_index < 0 or document_index >= len(self._document_max_term_counts):
            return 0
        return self._document_max_term_counts[document_index]
