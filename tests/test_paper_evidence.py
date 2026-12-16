"""Automated verification test wrapping the complete paper evidence audit."""

from __future__ import annotations

import unittest

from benchmarks.verify_paper_evidence import main as verify_main


class TestPaperEvidenceAudit(unittest.TestCase):
    def test_full_paper_evidence_integrity(self) -> None:
        self.assertEqual(verify_main(), 0)


if __name__ == "__main__":
    unittest.main()
