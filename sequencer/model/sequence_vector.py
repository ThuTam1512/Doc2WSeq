from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import sqrt
from typing import Dict, List, Mapping, MutableMapping, Optional


class VectorizationType(Enum):
    """Semantic label describing what a vector's values represent."""

    BAG_OF_WORDS = "BAG_OF_WORDS"
    TF_IDF = "TF_IDF"
    WORD_EMBEDDING = "WORD_EMBEDDING"
    CUSTOM = "CUSTOM"


@dataclass(slots=True)
class SequenceVector:
    document_id: str
    sparse_vector: Optional[MutableMapping[int, float]] = None
    dense_vector: Optional[List[float]] = None
    vector_type: VectorizationType = VectorizationType.CUSTOM
    metadata: Dict[str, object] = field(default_factory=dict)

    def get_dimension(self) -> int:
        """Returns the vector dimensionality based on dense vector length or vocabulary size."""
        if self.dense_vector is not None:
            return len(self.dense_vector)
        if self.sparse_vector is not None and "vocabulary_size" in self.metadata:
            return int(self.metadata["vocabulary_size"])
        return 0

    def get_sparsity(self) -> float:
        """Returns the sparsity ratio for sparse vectors as 1 - (nnz / V)."""
        if self.sparse_vector is not None and "vocabulary_size" in self.metadata:
            vocab_size = int(self.metadata["vocabulary_size"])
            if vocab_size == 0:
                return 0.0
            return 1.0 - (len(self.sparse_vector) / vocab_size)
        return 0.0

    def get_l2_norm(self) -> float:
        """Returns the L2 norm for dense or sparse vectors."""
        values = []
        if self.dense_vector is not None:
            values = self.dense_vector
        elif self.sparse_vector is not None:
            values = list(self.sparse_vector.values())
        return sqrt(sum(value * value for value in values))

    def get_non_zero_count(self) -> int:
        """Returns the number of non-zero entries in the vector."""
        if self.sparse_vector is not None:
            return len(self.sparse_vector)
        if self.dense_vector is not None:
            return sum(1 for value in self.dense_vector if value != 0.0)
        return 0

    def get_top_features(self, n: int) -> Mapping[int, float]:
        """Returns the top-N sparse features by descending value."""
        if self.sparse_vector is None:
            return {}
        sorted_items = sorted(self.sparse_vector.items(), key=lambda item: item[1], reverse=True)
        return dict(sorted_items[:n])

    def to_dense_array(self, vocabulary_size: int) -> List[float]:
        """Converts the vector to a dense array for a given vocabulary size."""
        if self.dense_vector is not None:
            return list(self.dense_vector)
        dense = [0.0] * vocabulary_size
        if self.sparse_vector is not None:
            for index, value in self.sparse_vector.items():
                if 0 <= index < vocabulary_size:
                    dense[index] = value
        return dense

    def to_formatted_string(self, max_features: int, feature_names: List[str] | None = None) -> str:
        """Renders the vector as a human-readable multi-line string with stats and top features."""
        parts = [
            f"Document ID: {self.document_id}",
            f"Vectorization Type: {self.vector_type.value}",
            f"Dimension: {self.get_dimension()}",
            f"L2 Norm: {self.get_l2_norm():.6f}",
        ]
        if self.sparse_vector is not None:
            parts.extend([
                f"Sparsity: {self.get_sparsity() * 100:.2f}%",
                f"Non-zero features: {len(self.sparse_vector)}",
                "Top features (TokenName : TF-IDF Value):",
            ])
            for index, value in self.get_top_features(max_features).items():
                token_name = feature_names[index] if feature_names and index < len(feature_names) else f"token_{index}"
                parts.append(f"  {token_name}: {value:.6f}")
        elif self.dense_vector is not None:
            snippet = ", ".join(f"{value:.6f}" for value in self.dense_vector[:max_features])
            parts.append(f"Dense vector (first {min(max_features, len(self.dense_vector))} values): {snippet}")
        if self.metadata:
            parts.append("Metadata:")
            parts.extend(f"  {key}: {value}" for key, value in self.metadata.items())
        return "\n".join(parts)
