from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(slots=True)
class DocumentSequence:
    document_id: str
    original_text: str
    tokens: List[str]
    integer_sequence: List[int]
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_formatted_string(self) -> str:
        """Renders the document sequence as a human-readable multi-line string, including base fields and metadata."""
        metadata_lines = "".join(
            f"  {key}: {value}\n" for key, value in self.metadata.items()
        )
        base = (
            f"Document ID: {self.document_id}\n"
            f"Original Text: {self.original_text}\n"
            f"Token Count: {len(self.tokens)}\n"
            f"Tokens: {self.tokens}\n"
            f"Sequence Length: {len(self.integer_sequence)}\n"
            f"Integer Sequence: {self.integer_sequence}\n"
        )
        if metadata_lines:
            return f"{base}Metadata:\n{metadata_lines}"
        return base

    @property
    def token_count(self) -> int:
        """Returns the number of tokens in the sequence."""
        return len(self.tokens)

    @property
    def sequence_length(self) -> int:
        """Returns the number of integer IDs in the sequence."""
        return len(self.integer_sequence)
