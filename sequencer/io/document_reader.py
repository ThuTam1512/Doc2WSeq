from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List


class DocumentFormat(Enum):
    """Supported strategies for splitting a text file into documents."""

    SINGLE_DOCUMENT = "single_document"
    LINE_PER_DOCUMENT = "line_per_document"
    PARAGRAPH_PER_DOCUMENT = "paragraph_per_document"


class DocumentReader:
    """Reads plain-text documents using a configurable split policy."""
    def __init__(self, file_path: str | Path, document_format: DocumentFormat = DocumentFormat.SINGLE_DOCUMENT) -> None:
        """Initializes the reader with a file path and document splitting format."""
        self._path = Path(file_path)
        self._format = document_format

    def read_documents(self) -> List[str]:
        """Reads documents from the configured file."""
        if not self._path.exists():
            raise FileNotFoundError(f"File not found: {self._path}")

        if self._format is DocumentFormat.SINGLE_DOCUMENT:
            return [self._path.read_text(encoding="utf-8", errors="ignore")]
        if self._format is DocumentFormat.LINE_PER_DOCUMENT:
            return self._read_line_per_document()
        if self._format is DocumentFormat.PARAGRAPH_PER_DOCUMENT:
            return self._read_paragraph_per_document()
        raise ValueError(f"Unknown document format: {self._format}")

    def _read_line_per_document(self) -> List[str]:
        """Splits the file into documents where each non-empty line represents a document."""
        documents: List[str] = []
        with self._path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    documents.append(stripped)
        return documents

    def _read_paragraph_per_document(self) -> List[str]:
        """Splits the file into paragraph documents separated by blank lines, joining lines within paragraphs."""
        documents: List[str] = []
        buffer: List[str] = []
        with self._path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    buffer.append(stripped)
                elif buffer:
                    documents.append(" ".join(buffer))
                    buffer = []
        if buffer:
            documents.append(" ".join(buffer))
        return documents

    def file_exists(self) -> bool:
        """Checks if the configured file path exists on disk."""
        return self._path.exists()

    def get_file_size(self) -> int:
        """Returns the file size in bytes."""
        return self._path.stat().st_size
