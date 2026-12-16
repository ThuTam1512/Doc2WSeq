from __future__ import annotations

from enum import Enum


class TFFormula(Enum):
    """Term-frequency (TF) formula variants supported by the TF-IDF subsystem."""

    TERM_FREQUENCY = ("Term Frequency", "f(t,d) / Σf(t',d)")

    def __init__(self, display_name: str, formula: str) -> None:
        """Initializes enum with display name and formula."""
        self.display_name = display_name
        self.formula = formula

    def calculate(self, term_count: int, total_terms: int, max_term_count: int, k: float = 0.5) -> float:
        """Computes TF value for a term in a document."""
        if self is TFFormula.TERM_FREQUENCY:
            return (term_count / total_terms) if total_terms > 0 else 0.0
        return 0.0
