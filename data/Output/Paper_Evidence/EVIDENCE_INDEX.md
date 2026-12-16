# Doc2WSeq Manuscript Traceability Matrix (Q1 / SoftwareX)

Every claim, table, and figure in the *SoftwareX* manuscript (`Tables 1–7`, `Figures 1–4`) maps directly to archived artefacts and portable verification scripts below.

> **Table numbering note:** Archived folder and summary filenames retain the original expanded numbering (`Tables 1–10`, `Tables A1–A2`). In the condensed *SoftwareX* manuscript: **Paper Table 1** = Software functionalities; **Paper Tables 2–4** = Scenario 1 & 2 (archived `01_Scenarios_Tables1_to_5_Figure2/`); **Paper Table 5** = UD English-GENTLE 100-run comparison (archived `Table 6`); **Paper Table 6** = EWT/PUD/AGID + 7-corpora summary (archived `Tables A1–A2` & `03_Seven_Corpora_Benchmark/`); **Paper Table 7** = Reuter_50_50 3-run determinism & full-position `W-PrefixSpan` (archived `Tables 7–10`).

| Manuscript Item | Archived Artefacts | Portable Verification Command |
| :--- | :--- | :--- |
| **Figure 1** (Pipeline Architecture) | `figures/Figure1_Architecture.{png,svg}` | `python benchmarks/verify_paper_evidence.py` |
| **Tables 2–4 & Figure 2** (Scenario 1 & 2, L2 Norm `0.110843`) | `01_Scenarios_Tables1_to_5_Figure2/`, `figures/Figure2_*.png` | `python -m unittest tests.test_scenarios_and_formulas` |
| **Table 5, Table 6 (EWT/PUD/AGID) & Figure 3** (100-run UD & AGID) | `02_Lemmatisation_Table6_Figure3_100x/TABLE6_AND_APPENDIX_SUMMARY.md`, `figures/Figure3_*` | `python benchmarks/benchmark_100x_lemmatisation.py --verify-archived` & `python benchmarks/plot_figure3_100x.py` |
| **Table 6 (7-Corpus) & Section 3.5** (Speedups & Jaccard) | `03_Seven_Corpora_Benchmark/SEVEN_CORPORA_SUMMARY.md` | `python benchmarks/benchmark_7corpora.py --verify-archived` |
| **Table 7, Section 3.6 & Figure 4** (`Reuter_50_50` 5,000 docs, 3-run SHA-256 & full-position `W-PrefixSpan`) | `benchmarks/wprefixspan/src/*.java`, `04_Reuter50_50_5000docs_Tables7_to_10_Figure4/TABLES7_TO_10_SUMMARY.md`, `WPrefixSpan_3Runs/`, `wprefixspan_top10_table10.json`, `figures/Figure4_*.png` | `python benchmarks/run_wprefixspan_downstream.py --verify-archived --java-recheck` |
| **Full Automated Audit** | `data/Output/AUDIT_VERIFICATION_REPORT.md` | `python -m unittest discover -s tests -v` |
