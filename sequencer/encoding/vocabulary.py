from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Iterable, Mapping


class Vocabulary:
    """Manages token-to-integer mapping with frequency filtering, reserving special tokens for padding and unknown words."""
    def __init__(self, min_frequency: int = 1, unknown_token: str = "<UNK>", padding_token: str = "<PAD>") -> None:
        """Initializes an empty vocabulary with special tokens and frequency threshold."""
        self._min_frequency = max(1, int(min_frequency))
        self._unknown_token = unknown_token
        self._padding_token = padding_token
        self._token_to_index: "OrderedDict[str, int]" = OrderedDict()
        self._index_to_token: "OrderedDict[int, str]" = OrderedDict()
        self._next_index = 0
        self._add_special_token(padding_token)
        self._add_special_token(unknown_token)

    def build_from_documents(self, documents: Iterable[Iterable[str]]) -> None:
        """Builds the vocabulary from tokenized documents, filtering tokens by minimum frequency and preserving first-appearance order."""
        self._token_to_index = OrderedDict()
        self._index_to_token = OrderedDict()
        self._next_index = 0
        self._add_special_token(self._padding_token)
        self._add_special_token(self._unknown_token)

        token_counts: Counter[str] = Counter()
        seen_tokens = OrderedDict()
        for tokens in documents:
            for token in tokens:
                token_counts[token] += 1
                if token not in seen_tokens:
                    seen_tokens[token] = None

        for token in seen_tokens:
            if token_counts[token] >= self._min_frequency:
                self.add_token(token)
        print(
            f"Vocabulary built: {self.get_size()} unique tokens (min_freq={self._min_frequency})"
        )

    def build_from_token_list(self, ordered_tokens: "Iterable[str]", token_counts: Mapping[str, int]) -> None:
        """Constructs the vocabulary from a pre-ordered token list filtered by minimum corpus frequency, avoiding redundant document iteration."""
        self._token_to_index = OrderedDict()
        self._index_to_token = OrderedDict()
        self._next_index = 0
        self._add_special_token(self._padding_token)
        self._add_special_token(self._unknown_token)
        min_freq = self._min_frequency
        for token in ordered_tokens:
            if token_counts.get(token, 0) >= min_freq:
                self.add_token(token)
        print(
            f"Vocabulary built: {self.get_size()} unique tokens (min_freq={self._min_frequency})"
        )

    def build_from_frequencies(self, token_counts: Mapping[str, int]) -> None:
        """Constructs the vocabulary from a pre-computed frequency mapping, ordered by descending count."""
        counter = Counter(token_counts)
        for token, count in counter.most_common():
            if count >= self._min_frequency:
                self.add_token(token)
        print(
            f"Vocabulary built: {self.get_size()} unique tokens (min_freq={self._min_frequency})"
        )

    def add_token(self, token: str) -> None:
        """Adds a token to the vocabulary if it is not already present and not a special token."""
        if token in (self._unknown_token, self._padding_token):
            return
        if token not in self._token_to_index:
            self._token_to_index[token] = self._next_index
            self._index_to_token[self._next_index] = token
            self._next_index += 1

    def _add_special_token(self, token: str) -> None:
        """Adds a special token to the vocabulary, bypassing frequency checks."""
        if token not in self._token_to_index:
            self._token_to_index[token] = self._next_index
            self._index_to_token[self._next_index] = token
            self._next_index += 1

    def get_index(self, token: str) -> int:
        """Retrieves the integer index for a token, defaulting to the unknown token index if not found."""
        return self._token_to_index.get(token, self._token_to_index[self._unknown_token])

    def get_token(self, index: int) -> str:
        """Retrieves the token string for an integer index, defaulting to the unknown token if not found."""
        return self._index_to_token.get(index, self._unknown_token)

    def contains(self, token: str) -> bool:
        """Checks if a token is present in the vocabulary."""
        return token in self._token_to_index

    def get_size(self) -> int:
        """Returns the total number of tokens in the vocabulary, including special tokens."""
        return len(self._token_to_index)

    def get_unknown_index(self) -> int:
        """Returns the index of the unknown token."""
        return self._token_to_index[self._unknown_token]

    def get_padding_index(self) -> int:
        """Returns the index of the padding token."""
        return self._token_to_index[self._padding_token]

    def get_all_tokens(self) -> Iterable[str]:
        """Iterates over all tokens in the vocabulary in assignment order."""
        return self._token_to_index.keys()

    def get_statistics(self) -> Mapping[str, object]:
        """Provides a summary of vocabulary parameters and size."""
        return {
            "vocabulary_size": self.get_size(),
            "min_frequency": self._min_frequency,
            "unknown_token": self._unknown_token,
            "padding_token": self._padding_token,
        }

    def __repr__(self) -> str:
        """Returns a string representation of the vocabulary for debugging."""
        return f"Vocabulary(size={self.get_size()}, min_freq={self._min_frequency})"
