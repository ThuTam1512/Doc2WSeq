# Doc2WSeq v1.0.0 — Reproducibility Capsule & Standalone Windows Executable

This release provides both the **standalone Windows executable** for general end users (no Python installation required) and the **reproducibility capsule** containing the verified execution logs, benchmark outputs, checksums, and UI snapshots used to compute and validate every table and figure in the accompanying *SoftwareX* manuscript.

---

## Environment

### Option A — Standalone Windows Binary (No Python Required)
- **Operating System**: Windows 10 / Windows 11 (64-bit, CPU-only)
- **Bundled Runtime**: `Python 3.13.14`, `spaCy v3.8.18` (`en_core_web_sm`), `LemmInflect v0.2.3`, `NLTK v3.10.4` (`wordnet.zip`), `psutil`, and `Tkinter` GUI

### Option B — Source Execution (For Developers & Reproducibility)
- **Python**: `3.10+` (`3.13.14` used in the reported benchmark runs)
- **Reference Hardware**: Intel Core i7-13650HX, 15.71 GB DDR5 RAM, Windows 11 (CPU-only)

Install from repository root:

```powershell
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet
```

---

## Benchmark & Verification Protocol

- **Lemmatisation Benchmarks (`Table 6`, `Figure 3`)**: `100` sequential, isolated runs per configuration (`S1`–`S4`) on pre-tokenised `UD English-GENTLE` (`1,334` sentences / `17,799` tokens; `7,389` open-class content tokens), `UD-EWT`, `UD-PUD`, and `AGID` (`142,016` inflections), with `1` excluded warm-up pass and cache/model resets outside timed intervals. Metrics report all-token & content-word case-insensitive exact match (%), wall-clock Mean ± SD (s), latency (ms/line), throughput (tokens/s), single-core CPU utilisation (`% 1 core`), and peak RSS (`MiB`).
- **Seven-Corpus Evaluation (`Section 3.5.1`)**: `AG News`, `Reuters-21578`, `20 Newsgroups`, `Cranfield`, `NFCorpus`, `SciFact`, and `PubMed 200k RCT`, comparing throughput speedup, lemma-vocabulary Jaccard similarity, and vocabulary reduction.
- **Downstream & Determinism Verification (`Tables 7–10`, `Figure 4`)**: `3` independent executions on `5,000` `Reuter_50_50` documents (`minWS = 0.05` in `W-PrefixSpan`), verified bit-for-bit via `SHA-256` after canonical record ordering and exclusion of wall-clock timestamps.
- **Illustrative Scenarios (`Tables 1–5`, `Figure 2`)**: `Scenario 1` (`Doc1` and `Doc2` separately, $N = 1$) and `Scenario 2` (joint corpus, $N = 2$) under standard TF ($f_{t,d}/m_d$), smoothed base-10 IDF ($\log_{10}(N / (1 + n_t)) + 1$), and $L_2$-normalised TF-IDF.

---

## Reproduce Examples & Audit Evidence

### 1. Run via Standalone GUI (For General Users)
1. Download **`Doc2WSeq - Documents to Weighted Sequences.exe`** from **Assets** below.
2. Double-click the `.exe` *(wait ~3–10 s on first launch while bundled NLP models extract; if Windows SmartScreen prompts, click **More info $\rightarrow$ Run anyway**)*.
3. Select an input folder of `.txt` files (subfolders automatically serve as class labels; e.g., `data\Input` runs `Scenario 2` out of the box), pick an output folder, and click **RUN PIPELINE**.
4. Inspect stage-by-stage text snapshots in the **Documents** tab, execution timings in **Execution Log**, or export `.csv`, `.txt`, and `.json` sequences under **Save Options** (`Token Name` / `Token ID` / `Token ID + Name`; `Raw TF-IDF` / `L2-normalized TF-IDF`; **Keep repetitions** enabled by default with 6-decimal weights).

### 2. Recompute Paper Scenarios via CLI

```powershell
# Scenario 2: Corpus Mode (N = 2: Doc1 + Doc2; Tables 4–5)
python run_app.py --cli --input data\Input --output-dir data\Output_Scenario2

# Scenario 1 – Example 1: Single Document (Doc1; Tables 1–2)
python run_app.py --cli --input data\Input\A --output-dir data\Output_Doc1

# Scenario 1 – Example 2: Single Document (Doc2; Table 3)
python run_app.py --cli --input data\Input\B --output-dir data\Output_Doc2
```

*(Headless CLI also works directly with the standalone executable: `.\Doc2WSeq - Documents to Weighted Sequences.exe --cli --input <folder> --output-dir <output>`. In Windows PowerShell, because it is a GUI-subsystem binary, wrap calls with `Start-Process -Wait -NoNewWindow -FilePath ".\Doc2WSeq - Documents to Weighted Sequences.exe" -ArgumentList @("--cli","--input","<folder>","--output-dir","<output>")` so the shell waits for completion.)*

### 3. Archived Outputs, Figures & Verification Scripts
All verified audit logs, tables, figures, and checksums are archived inside `figures/`, `benchmarks/`, and `data/Output/`:

- `figures/` — Complete manuscript figures (`Figure 1`–`Figure 4`, 600 DPI `.png` and vector `.svg` for `Figure 1` & `Figure 3`, plus GUI snapshots for `Figure 2` & `Figure 4`)
- `benchmarks/wprefixspan/` — Standalone Java `W-PrefixSpan` source code used for downstream validation (auto-compiled by `benchmarks/run_wprefixspan_downstream.py --verify-archived --java-recheck`, JDK 11+)
- `benchmarks/` & `tests/` — Portable scripts (`verify_paper_evidence.py`, `run_wprefixspan_downstream.py`, `benchmark_100x_lemmatisation.py`, `benchmark_7corpora.py`, `verify_reuter5k_determinism.py`, `plot_figure3_100x.py`) and live `unittest` suite
- `data/Input/` — Illustrative `Scenario 1–2` inputs (`A/doc1.txt`, `B/doc2.txt`) plus `reuter+50+50.zip` (`16.57 MB`, SHA-256 `af5ad0ed...`; UCI `doi: 10.24432/C5DS42`) for reproducing `Table 7` via `python benchmarks/verify_reuter5k_determinism.py --zip-path data\Input\reuter+50+50.zip --out-root tmp\reuter5k_runs --min-ws 0.05`
- `data/Output/Paper_Evidence/EVIDENCE_INDEX.md` — Full reviewer traceability matrix mapping manuscript `Tables 1–7` (and archived folders `Tables 1–10` / `A1–A2`) and `Figures 1–4`
- `data/Output/AUDIT_VERIFICATION_REPORT.md` (and `.json`) — automated `9/9 PASS` verification summary
- `data/Output/run_manifest.json` & `console_execution_log.txt` — canonical 5,000-doc `Reuter_50_50` execution (`39,428` vocabulary tokens; `1,330,825` retained positions)
- `data/Output/Paper_Evidence/01_Scenarios_Tables1_to_5_Figure2/` — Scenario 1 (`Doc1`, `Doc2`), Scenario 2 (`N = 2`), and `Figure 2` GUI screenshots
- `data/Output/Paper_Evidence/02_Lemmatisation_Table6_Figure3_100x/` — `results_100x_comparison.{json,xlsx}` & 600 DPI `Figure 3` (`.png`, `.svg`)
- `data/Output/Paper_Evidence/03_Seven_Corpora_Benchmark/doc2wseq_7corpora_ptb_results.json` — 7-corpus cross-system metrics
- `data/Output/Paper_Evidence/04_Reuter50_50_5000docs_Tables7_to_10_Figure4/` — `Figure 4` screenshots, `summary_5000_3runs.json`, `vocab_id_to_token.json`, and 3-run full-position `W-PrefixSpan` outputs (`db_fullpos.txt` `1,330,825` pos., `w_L2_txt_mean.txt` mean L2 from 6-dec scores stored at 8 decimals, `patterns_0.05.txt` `57,820` patterns, `patterns_unweighted_0.05.txt` `62,695` patterns)

---

## Assets & Checksums

| File | Description | Size | SHA-256 |
| :--- | :--- | :--- | :--- |
| `Doc2WSeq - Documents to Weighted Sequences.exe` | Standalone Windows 10/11 (x64) GUI & CLI executable | 204.37 MB (`214,302,007` bytes) | `B703E6F8DB4FE3E1017AC9636A6C9E288C97E17785F9620C6EE2768DC55F728F` |
| `CHECKSUMS_SHA256.txt` | SHA-256 verification digest for the release binary | 114 B | — |
| Source code (`.zip` / `.tar.gz`) | Auto-generated GitHub source archive (includes `sequencer/`, `data/Input/`, and `Paper_Evidence/`) | — | — |
