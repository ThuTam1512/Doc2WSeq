from __future__ import annotations

from collections import Counter, OrderedDict
from math import log, log10, sqrt
from typing import Dict, List, Mapping, MutableMapping, Sequence


class TfidfVectorizer:
    """Converts tokenized documents into TF-IDF vectors."""

    def __init__(self, use_sublinear_tf: bool = False) -> None:
        """Initializes the vectorizer."""
        self._use_sublinear_tf = use_sublinear_tf
        self._vocabulary: List[str] = []
        self._vocabulary_index: Dict[str, int] = {}
        self._idf_scores: Dict[str, float] = {}
        self._idf_by_index: List[float] = []
        self._total_documents: int = 0

    def fit(self, documents: Sequence[Sequence[str]]) -> None:
        """Builds the vocabulary and pre-computes IDF scores."""
        if not documents:
            self._vocabulary = []
            self._vocabulary_index = {}
            self._idf_scores = {}
            self._idf_by_index = []
            return

        unique_tokens: OrderedDict[str, None] = OrderedDict()
        for tokens in documents:
            for token in tokens:
                unique_tokens.setdefault(token, None)

        document_frequency: Counter[str] = Counter()
        for tokens in documents:
            document_frequency.update(set(tokens))

        self.initialize(list(unique_tokens.keys()), document_frequency, len(documents))

    def transform(self, documents: Sequence[Sequence[str]]) -> List[Dict[int, float]]:
        """Transform documents into L2-normalized TF-IDF sparse vectors."""
        return [self.transform_single(tokens) for tokens in documents]

    def transform_from_counters(
        self,
        term_counters: Sequence[Mapping[str, int]],
        total_terms: Sequence[int] | None = None,
    ) -> List[Dict[int, float]]:
        """Transforms precomputed term counters into TF-IDF vectors."""
        vectors: List[Dict[int, float]] = []
        for idx, counter in enumerate(term_counters):
            doc_total_terms = total_terms[idx] if total_terms is not None else sum(counter.values())
            vector: Dict[int, float] = {}
            if doc_total_terms == 0:
                vectors.append(vector)
                continue
            for token, count in counter.items():
                vocab_index = self._vocabulary_index.get(token)
                if vocab_index is None:
                    continue
                tf = self._compute_tf(count, doc_total_terms)
                idf = self._idf_by_index[vocab_index] if 0 <= vocab_index < len(self._idf_by_index) else 1.0
                vector[vocab_index] = tf * idf
            vectors.append(self._normalize_l2(vector))
        return vectors

    def transform_single(self, tokens: Sequence[str]) -> Dict[int, float]:
        """Transforms a single token list into a TF-IDF vector."""
        if not tokens:
            return {}
        term_counts = Counter(tokens)
        total_terms = len(tokens)
        vector: Dict[int, float] = {}
        for token, count in term_counts.items():
            index = self._vocabulary_index.get(token)
            if index is None:
                continue
            tf = self._compute_tf(count, total_terms)
            idf = self._idf_by_index[index] if 0 <= index < len(self._idf_by_index) else 1.0
            vector[index] = tf * idf
        return self._normalize_l2(vector)

    def fit_transform(self, documents: Sequence[Sequence[str]]) -> List[Dict[int, float]]:
        """Convenience method: `fit` then `transform`."""
        self.fit(documents)
        return self.transform(documents)

    def to_dense_array(self, sparse_vector: Mapping[int, float]) -> List[float]:
        """Convert a sparse TF-IDF mapping to a dense list."""
        dense = [0.0] * len(self._vocabulary)
        for index, value in sparse_vector.items():
            if 0 <= index < len(dense):
                dense[index] = value
        return dense

    def get_feature_names(self) -> List[str]:
        """Return vocabulary tokens in feature-index order."""
        return list(self._vocabulary)

    def get_idf_scores(self) -> Mapping[str, float]:
        """Return a copy of token -> IDF mapping."""
        return dict(self._idf_scores)

    def get_vocabulary_size(self) -> int:
        """Return number of vocabulary features."""
        return len(self._vocabulary)

    def get_statistics(self) -> Mapping[str, object]:
        """Return a JSON-friendly summary including basic IDF stats when fitted."""
        if not self._idf_scores:
            return {
                "vocabulary_size": len(self._vocabulary),
                "sublinear_tf": self._use_sublinear_tf,
                "vectorization_type": "TF-IDF",
            }
        values = list(self._idf_scores.values())
        return {
            "vocabulary_size": len(self._vocabulary),
            "sublinear_tf": self._use_sublinear_tf,
            "vectorization_type": "TF-IDF",
            "idf_mean": sum(values) / len(values),
            "idf_min": min(values),
            "idf_max": max(values),
        }

    def _compute_tf(self, term_count: int, total_terms: int) -> float:
        """Computes term frequency using standard or sublinear (1 + log) weighting depending on configuration."""
        if term_count <= 0 or total_terms <= 0:
            return 0.0
        if self._use_sublinear_tf:
            return 1.0 + log(term_count)
        return term_count / total_terms

    def initialize(
        self,
        vocabulary_tokens: Sequence[str],
        document_frequency: Mapping[str, int],
        total_documents: int,
    ) -> None:
        """Initializes vocabulary/index and computes IDF values via log10(N/(df+1))+1."""
        self._vocabulary = list(vocabulary_tokens)
        self._vocabulary_index = {token: idx for idx, token in enumerate(self._vocabulary)}
        self._total_documents = max(1, total_documents)
        self._idf_scores = {}
        self._idf_by_index = [1.0] * len(self._vocabulary)
        for token in self._vocabulary:
            df = document_frequency.get(token, 0)
            idf = log10(self._total_documents / (df + 1)) + 1.0
            self._idf_scores[token] = idf
            index = self._vocabulary_index[token]
            self._idf_by_index[index] = idf
        print(f"TF-IDF vocabulary initialised: {len(self._vocabulary)} unique features")

    @staticmethod
    def _normalize_l2(vector: MutableMapping[int, float]) -> Dict[int, float]:
        """L2-normalize a sparse vector mapping."""
        norm = sqrt(sum(value * value for value in vector.values()))
        if norm == 0.0:
            return dict(vector)
        return {index: value / norm for index, value in vector.items()}
