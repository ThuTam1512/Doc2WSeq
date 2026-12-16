from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, Sequence


class BagOfWordsVectorizer:
    def __init__(self, binary: bool = False) -> None:
        """Initializes the Bag-of-Words vectorizer."""
        self._vocabulary: List[str] = []
        self._vocabulary_index: Dict[str, int] = {}
        self._binary = binary

    def fit(self, documents: Sequence[Sequence[str]]) -> None:
        """Builds vocabulary from tokenized documents."""
        unique_tokens = OrderedDict()
        for tokens in documents:
            for token in tokens:
                unique_tokens.setdefault(token, len(unique_tokens))
        self._vocabulary = list(unique_tokens.keys())
        self._vocabulary_index = dict(unique_tokens)
        print(f"BoW vocabulary fitted: {len(self._vocabulary)} unique features")

    def set_vocabulary(self, tokens: Sequence[str]) -> None:
        """Sets the feature vocabulary explicitly."""
        self._vocabulary = list(tokens)
        self._vocabulary_index = {token: idx for idx, token in enumerate(self._vocabulary)}
        print(f"BoW vocabulary initialised: {len(self._vocabulary)} unique features")

    def transform(self, documents: Sequence[Sequence[str]]) -> List[Dict[int, float]]:
        """Transforms documents into sparse BoW vectors."""
        return [self.transform_single(tokens) for tokens in documents]

    def transform_from_counters(self, term_counters: Sequence[Mapping[str, int]]) -> List[Dict[int, float]]:
        """Transforms precomputed term counters into sparse vectors."""
        return [self._vector_from_counter(counter) for counter in term_counters]

    def transform_single(self, tokens: Sequence[str]) -> Dict[int, float]:
        """Vectorizes a single document's token stream."""
        counter: Dict[str, int] = {}
        for token in tokens:
            counter[token] = counter.get(token, 0) + 1
        return self._vector_from_counter(counter)

    def _vector_from_counter(self, counter: Mapping[str, int]) -> Dict[int, float]:
        """Converts token counts to sparse index-based vectors."""
        vector: Dict[int, float] = {}
        if self._binary:
            for token in counter.keys():
                index = self._vocabulary_index.get(token)
                if index is not None:
                    vector[index] = 1.0
            return vector

        for token, count in counter.items():
            index = self._vocabulary_index.get(token)
            if index is not None:
                vector[index] = float(count)
        return vector

    def fit_transform(self, documents: Sequence[Sequence[str]]) -> List[Dict[int, float]]:
        """Fits vocabulary and transforms documents in one call."""
        self.fit(documents)
        return self.transform(documents)

    def to_dense_array(self, sparse_vector: Dict[int, float]) -> List[float]:
        """Converts sparse vector to dense array."""
        dense = [0.0] * len(self._vocabulary)
        for index, value in sparse_vector.items():
            if 0 <= index < len(dense):
                dense[index] = value
        return dense

    def get_feature_names(self) -> List[str]:
        """Returns feature names in index order."""
        return list(self._vocabulary)

    def get_vocabulary_size(self) -> int:
        """Returns the number of features in vocabulary."""
        return len(self._vocabulary)

    def get_statistics(self) -> Dict[str, object]:
        """Returns summary of vectorizer configuration."""
        return {
            "vocabulary_size": len(self._vocabulary),
            "binary_mode": self._binary,
            "vectorization_type": "Bag-of-Words",
        }
