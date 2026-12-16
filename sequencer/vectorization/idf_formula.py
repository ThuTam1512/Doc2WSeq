from __future__ import annotations

from enum import Enum
import math


class IDFFormula(Enum):
    """Inverse-document-frequency (IDF) formula variants for TF-IDF."""

    IDF_SMOOTH = ("Inverse Document Frequency Smooth", "log10(N / (n(t)+1)) + 1")

    def __init__(self, display_name: str, formula: str) -> None:
        """Initializes enum with display name and formula."""
        self.display_name = display_name
        self.formula = formula

    def calculate(self, total_documents: int, document_frequency: int, max_document_frequency: int = 0) -> float:
        """Computes IDF value for given corpus statistics."""
        if total_documents <= 0:
            return 0.0
        document_frequency = max(0, int(document_frequency))
        if self is IDFFormula.IDF_SMOOTH:
            return math.log10(total_documents / (document_frequency + 1)) + 1.0
        return 0.0
