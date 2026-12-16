from __future__ import annotations

from typing import Iterable, List, Sequence

from .vocabulary import Vocabulary


class IntegerEncoder:
    def __init__(self, vocabulary: Vocabulary) -> None:
        """Initializes the encoder with a bound vocabulary for token-to-integer mapping."""
        self._vocabulary = vocabulary

    def encode(self, tokens: Sequence[str]) -> List[int]:
        """Encodes a sequence of tokens into their corresponding integer IDs using the vocabulary."""
        return [self._vocabulary.get_index(token) for token in tokens]

    def encode_all(self, documents: Sequence[Sequence[str]]) -> List[List[int]]:
        """Encodes multiple tokenized documents into integer sequences, maintaining document order."""
        return [self.encode(tokens) for tokens in documents]

    def decode(self, indices: Sequence[int]) -> List[str]:
        """Decodes a sequence of integer IDs back into their corresponding token strings using the vocabulary."""
        return [self._vocabulary.get_token(index) for index in indices]

    def decode_all(self, sequences: Sequence[Sequence[int]]) -> List[List[str]]:
        """Decodes multiple integer sequences back into token sequences."""
        return [self.decode(seq) for seq in sequences]

    def pad_sequence(self, sequence: Sequence[int], max_length: int) -> List[int]:
        """Truncates or right-pads an integer sequence to a fixed length using the vocabulary padding index."""
        seq = list(sequence[:max_length])
        pad_needed = max_length - len(seq)
        if pad_needed > 0:
            seq.extend([self._vocabulary.get_padding_index()] * pad_needed)
        return seq

    def pad_all(self, sequences: Sequence[Sequence[int]], max_length: int | None = None) -> List[List[int]]:
        """Pads all sequences to a common maximum length, computing it from inputs if not provided."""
        if max_length is None:
            max_length = max((len(seq) for seq in sequences), default=0)
        return [self.pad_sequence(seq, max_length) for seq in sequences]

    @property
    def vocabulary(self) -> Vocabulary:
        """Provides access to the bound vocabulary instance."""
        return self._vocabulary
