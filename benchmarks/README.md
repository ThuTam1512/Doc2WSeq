# Reproducibility, Benchmark & Verification Scripts

This directory contains portable Python scripts and the standalone Java `W-PrefixSpan` miner (`benchmarks/wprefixspan/`) to audit every experimental table/figure in the accompanying *SoftwareX* manuscript (`Tables 1–7`; archived directory names reflect the expanded `Tables 1–10` / `Tables A1–A2` layout — see `data/Output/Paper_Evidence/EVIDENCE_INDEX.md`) and re-run benchmarks on clean hardware.

## Quick Offline Audit (No Extra Downloads Required)

```powershell
# 1. Verify all Figures (1-4), Scenario 1-2 vectors, Table 6 / A1-A2, 7-Corpus & Tables 7-10 logs
python benchmarks/verify_paper_evidence.py

# 2. Verify archived 3-run Reuter_50_50 & W-PrefixSpan outputs (Tables 7-10)
python benchmarks/run_wprefixspan_downstream.py --verify-archived

# 3. Print Table 6 & Appendix Tables A1-A2 from archived 100-run JSON
python benchmarks/benchmark_100x_lemmatisation.py --verify-archived

# 4. Print Section 3.5.1 7-corpus speedups, Jaccard & vocab reduction
python benchmarks/benchmark_7corpora.py --verify-archived

# 5. Regenerate 600 DPI Figure 3 (.png and .svg) from archived 100-run JSON
python benchmarks/plot_figure3_100x.py
```

## Full Live Re-Execution Scripts
- `benchmark_100x_lemmatisation.py` — 100-run isolated UD (`GENTLE`, `EWT`, `PUD`) lemmatisation benchmark (`--datasets gentle ewt pud --runs 100`; CoreNLP baseline requires `--corenlp-home`).
- `prepare_corpora.py` + `benchmark_7corpora.py` — Downloads and benchmarks the 7 public corpora (`AG News`, `Reuters-21578`, `20 Newsgroups`, `Cranfield`, `NFCorpus`, `SciFact`, `PubMed 200k RCT`).
- `verify_reuter5k_determinism.py` — 3-run isolated SHA-256 & W-PrefixSpan determinism harness for UCI `Reuter_50_50` (`--corpus-dir` or `--zip-path`).
- `run_wprefixspan_downstream.py` — Converts `documents_payload.json` into order- and repetition-preserving SPMF sequences (`db_fullpos.txt`) plus corpus-mean L2 weights (`w_L2_txt_mean.txt`, computed from 6-decimal per-document `tfidf_l2` and formatted to 8 decimals), auto-compiles `benchmarks/wprefixspan/src/`, and runs Java `W-PrefixSpan` (JDK 11+).
- `wprefixspan/` — Standalone Java source code (`src/`) and documentation for the `W-PrefixSpan` miner used in Section `3.6` (`Table 7`).

## External & Archived Benchmark Datasets
`Doc1`, `Doc2`, and the exact `Reuter_50_50` archive used in the manuscript are bundled under `data/Input/`. Other third-party linguistic benchmarks are fetched separately:
- **`Reuter_50_50` (5,000 docs, `Table 7` / `Figure 4`)**: Bundled at `data/Input/reuter+50+50.zip` (`16.57 MB`, SHA-256 `af5ad0ed...`; source: UCI Machine Learning Repository, `doi: 10.24432/C5DS42`). Run `python benchmarks/verify_reuter5k_determinism.py --zip-path data\Input\reuter+50+50.zip --out-root tmp\reuter5k_runs --min-ws 0.05` (extracts `C50train/` + `C50test/` with split prefixes and skips `Combined/`).
- **UD English-GENTLE (`en_gentle-ud-test.conllu`)**: `https://raw.githubusercontent.com/UniversalDependencies/UD_English-GENTLE/master/en_gentle-ud-test.conllu` (auto-fetched by `benchmark_100x_lemmatisation.py`).
- **UD English-EWT (`en_ewt-ud-test.conllu`)**: `https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-test.conllu` (auto-fetched).
- **UD English-PUD (`en_pud-ud-test.conllu`)**: `https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/master/en_pud-ud-test.conllu` (auto-fetched).
- **AGID (Automatically Generated Inflection Database, `infl.csv` — 142,016 unambiguous entries)**: Kevin Atkinson's English Speller Database / SCOWL (`http://wordlist.aspell.net/` and `https://github.com/en-wl/wordlist`; note exact upstream commit hash was not pinned in the archived JSON).
- **Seven Cross-Domain Corpora (`Table 6`)**: Automatically downloaded and sliced (`~15,000` words / max `300` docs per corpus) by `python benchmarks/prepare_corpora.py --data-dir <dir>` (exact source URLs are listed directly in `prepare_corpora.py`).
