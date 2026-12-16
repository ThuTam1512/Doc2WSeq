# Doc2WSeq — Documents to Weighted Sequences

**Doc2WSeq** is an open-source, configurable Python framework (GUI & CLI) that converts plain-text (`.txt`) documents into ordered **weighted token sequences** ready for **Weighted Sequential Pattern Mining (WSPM)**, while producing aligned Bag-of-Words (BoW) and TF-IDF representations from the same shared vocabulary and preprocessing state.

---

## Key Features

- **Unified 7-Stage Pipeline**:
  1. **Text Cleaning**: Strips HTML tags, URLs, email addresses, and non-word punctuation while normalising currency formats, preserving periods in abbreviations/decimals and apostrophes, and retaining original letter case for downstream POS tagging.
  2. **Tokenisation**: Deterministic segmentation preserving hyphenated words and abbreviations (stripping trailing periods), splitting possessive `'s` markers, and expanding supported English contractions.
  3. **POS-aware Lemmatisation (`LemmInflect-PTB`)**: Uses a lean `spaCy` (`en_core_web_sm`: `tok2vec` + `tagger`) pipeline for Penn Treebank (PTB) tagging with three-tier `LemmInflect` + `WordNet` OOV verification (and automatic `NLTK` fallback), converting tokens to lowercase afterwards.
  4. **Stop-word Filtering**: Removes stop words using the configurable `stop_word_custom.json` list (`"en"` by default) before vocabulary and statistical calculation.
  5. **Vocabulary Construction & Integer Encoding**: Reserves `<PAD>` (`0`) and `<UNK>` (`1`) and indexes distinct retained corpus tokens sequentially from `2` in first-appearance order.
  6. **BoW & $L_2$-Normalised TF-IDF Vectorisation**: Computes Bag-of-Words counts, Term Frequency (`f(t,d) / Σf(t',d)`, with optional sublinear TF `1 + ln f(t,d)`), smoothed base-10 IDF (`log10(N / (1 + n_t)) + 1`), and $L_2$-normalised weights.
  7. **Weighted-Sequence Construction**: Pairs each retained token ID with its document-level $L_2$-normalised TF-IDF weight in original appearance order (`<(ID, weight), ...>`), preserving term repetitions for WSPM.
- **Interactive GUI & Headless CLI**: Inspect per-stage snapshots (`Original`, `Preprocessed`, `After lemma`, `After stopword`, `TokenID string`, `TF-IDF`) in the Tkinter GUI, or automate batch corpora via `--cli`.
- **Reproducible by Design**: Deterministic vocabulary ordering, execution manifests (`run_manifest.json`), and portable `.txt`, `.csv`, and `.json` exports.

---

## Requirements & Installation (From Source)

- **Python**: `3.10+` (`3.10–3.13` recommended for prebuilt `spaCy` binary wheels)
- **Dependencies** (`requirements.txt`):
  - `spacy>=3.7.2` (with `en_core_web_sm`)
  - `lemminflect>=0.2.3`
  - `nltk>=3.9.1` (with `wordnet` corpus for Tier 3 OOV verification)
  - `psutil>=5.9.8`

Clone the repository and install dependencies:

```powershell
git clone https://github.com/ThuTam1512/Doc2WSeq.git
cd Doc2WSeq
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet
```

> **Reproducibility note:** If the NLTK `wordnet` corpus is missing from `NLTK_DATA`, Tier 3 WordNet verification is silently skipped (e.g., on `Reuter_50_50`, vocabulary changes from `39,428` to `39,444` due to tokens such as `baring`/`barings`). The standalone Windows executable bundles `wordnet.zip` automatically.

---

## Usage

### 1. Graphical Interface (GUI)

```powershell
python run_app.py
```

1. Click **BROWSE** under **SELECT INPUT FOLDER** to choose a directory of `.txt` files.
   - If the folder contains subfolders (e.g., `ClassA/*.txt`, `ClassB/*.txt`), subfolder names are assigned automatically as document labels.
   - If `.txt` files sit directly inside the selected folder, documents are labelled `"news"` by default.
2. Choose an output directory under **SELECT OUTPUT FOLDER**.
3. Click **RUN PIPELINE**.
4. Review processing logs in **Execution Log**, inspect per-document preprocessing stages in **Documents**, or export custom TF-IDF sequences via **SAVE OPTIONS** (`.csv`, `.txt`, `.json`; `Token Name` / `Token ID` / `Token ID + Name`; `Raw TF-IDF` / `L2-normalized TF-IDF`; **Keep repetitions** enabled by default with 6-decimal weights to preserve all ordered token occurrences per Eq. (4), or uncheck for first-occurrence deduplicated exports).

### 2. Command-Line Interface (CLI)

The default `data\Input` directory is preconfigured with the paper's `Doc1` (`data\Input\A\doc1.txt`) and `Doc2` (`data\Input\B\doc2.txt`) so both GUI (`RUN PIPELINE` with default paths) and CLI runs reproduce the paper examples out of the box:

```powershell
# Scenario 2: Corpus Mode (N = 2: Doc1 + Doc2; Tables 4–5)
python run_app.py --cli --input data\Input --output-dir data\Output

# Scenario 1 – Example 1: Single Document (Doc1; Tables 1–2)
python run_app.py --cli --input data\Input\A --output-dir data\Output_Doc1

# Scenario 1 – Example 2: Single Document (Doc2; Table 3)
python run_app.py --cli --input data\Input\B --output-dir data\Output_Doc2
```

> **Label note for Scenario 1:** Passing a single leaf directory (`data\Input\A` or `data\Input\B`) directly labels documents `"news"` by default (whereas the archived `Paper_Evidence/01_Scenarios_Tables1_to_5_Figure2/Scenario_1_*` runs used folder labels `A` and `B`). All tokens, integer IDs, BoW counts, and TF-IDF weights match `Tables 2–3` identically.

For the 5,000-document **Reuter_50_50** benchmark (Section `3.6` / `Table 7`; archived folder `Tables 7–10`), the exact archive used in the manuscript is bundled at [`data/Input/reuter+50+50.zip`](data/Input/reuter+50+50.zip) (`16.57 MB`, SHA-256 `af5ad0eddbcf3825305ce600f7da80ea2d30b5360c8fac166e14d225658bdb01`; originally from UCI Machine Learning Repository, `doi: 10.24432/C5DS42`). See [`data/Input/README.md`](data/Input/README.md) for the exact `C50train`/`C50test` prefixed extraction command (`python benchmarks/verify_reuter5k_determinism.py --zip-path data\Input\reuter+50+50.zip --out-root tmp\reuter5k_runs --min-ws 0.05`).

Key CLI flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--input` | `data/Input` | Path to an input directory of `.txt` files or a single `.txt` file |
| `-o`, `--output-dir` | `data/Output` | Directory where all pipeline outputs are written |
| `--min-frequency` | `1` | Minimum corpus frequency required for vocabulary inclusion |
| `--min-token-length` | `1` | Minimum character length of retained tokens |
| `--binary-bow` | `False` | Use binary term presence instead of counts in BoW vectors |
| `--sublinear-tf` | `False` | Use sublinear TF scaling (`1 + ln f(t,d)`) |
| `--keep-stop-words` | `False` | Disable stop-word filtering |

Run `python run_app.py --cli --help` to see all options.

### 3. Standalone Windows Executable (No Python Required)

For end users on Windows 10/11 who prefer not to install Python, download `Doc2WSeq - Documents to Weighted Sequences.exe` from the **Releases** page. See [RELEASE_README.md](RELEASE_README.md) for standalone instructions.

---

## Output Artefacts

Each run generates aligned output files in the chosen output directory:

| File | Description |
| :--- | :--- |
| `token_sequences.txt` / `.csv` / `.json` | Retained lowercased, lemmatised token sequences per document |
| `token_id_sequences.txt` | Encoded integer token-ID sequences (`<PAD>=0`, `<UNK>=1`, tokens `>=2`) |
| `bow_vectors.txt` | Sparse Bag-of-Words vectors (`<token:count>`) |
| `tfidf_vectors.txt` | Ordered sequence vectors with `TF`, `IDF`, `TFIDF_RAW`, and `TFIDF_L2` |
| `tfidf_tokens_full.txt` | Per-document retained token dump |
| `documents_payload.json` | Complete per-document snapshots across every stage (`original`, `preprocessed`, `after_tokenize`, `after_lemma`, `after_stopword`, `token_id_list`, `tfidf`) |
| `run_manifest.json` | Schema metadata, TF/IDF formula definitions, configuration flags, corpus counts, and stage-wise timings |

---

## Reproducibility, Downstream Mining & Paper Evidence

Every table (`Tables 1–7` in the manuscript; see `EVIDENCE_INDEX.md` for the mapping to archived expanded folders `Tables 1–10` / `Tables A1–A2`), figure (`Figures 1–4`), determinism SHA-256 digest, and downstream `W-PrefixSpan` artefact reported in the accompanying *SoftwareX* manuscript is archived and verifiable in this repository:
- [`data/Output/Paper_Evidence/EVIDENCE_INDEX.md`](data/Output/Paper_Evidence/EVIDENCE_INDEX.md) — Section-by-section & table-by-table reviewer traceability matrix (`Paper Tables 1–7` ↔ archived evidence)
- [`figures/`](figures) — Complete publication figures (`Figure 1` architecture diagram `.png`/`.svg`, `Figure 2` Scenario 2 UI snapshots, `Figure 3` 100-run lemmatisation chart `.png`/`.svg`, `Figure 4` 5,000-document `Reuter_50_50` UI snapshots)
- [`benchmarks/wprefixspan/`](benchmarks/wprefixspan) — Standalone Java source code for the downstream `W-PrefixSpan` weighted sequential pattern miner (compiled automatically by `benchmarks/run_wprefixspan_downstream.py` when JDK 11+ is available)
- [`data/Output/AUDIT_VERIFICATION_REPORT.md`](data/Output/AUDIT_VERIFICATION_REPORT.md) (and `.json`) — Automated `9/9 PASS` verification audit report
- [`data/Output/Paper_Evidence/SHA256SUMS.txt`](data/Output/Paper_Evidence/SHA256SUMS.txt) — Complete `80`-file SHA-256 manifest covering all figures, `W-PrefixSpan` sources, benchmark JSONs, logs, and 3-run `Reuter_50_50` outputs
- [`benchmarks/`](benchmarks) & [`tests/`](tests) — Portable benchmark runners, automated test suite, and evidence verifiers:

```powershell
# Run full live unit, formula, determinism, and paper-evidence test suite
python -m unittest discover -s tests -v

# Verify all figures, Scenario 1–2 vectors, Table 5–6 / A1–A2, 7-corpus & Reuter_50_50 / W-PrefixSpan logs
python benchmarks/verify_paper_evidence.py

# Compile & re-run Java W-PrefixSpan on archived run_1 to confirm byte-identical SHA-256 (requires JDK 11+)
python benchmarks/run_wprefixspan_downstream.py --verify-archived --java-recheck

# Print Table 6 / A1–A2 (100-run UD & AGID) and Section 3.5.1 (7-corpus) summaries
python benchmarks/benchmark_100x_lemmatisation.py --verify-archived
python benchmarks/benchmark_7corpora.py --verify-archived

# Regenerate 600 DPI Figure 3 (.png and .svg) from archived benchmark JSON
python benchmarks/plot_figure3_100x.py
```

---

## Repository Structure

```text
Doc2WSeq/
├── run_app.py                         # Unified GUI (default) and headless CLI (--cli) entry point
├── requirements.txt                   # Core Python dependencies
├── LICENSE / Licence.txt              # MIT License
├── CITATION.cff                       # Machine-readable citation metadata
├── README.md / RELEASE_README.md      # User manual and release reproducibility guide
├── sequencer/                         # Core Doc2WSeq Python package (11 subpackages)
│   ├── core/                          # CLI runner & I/O orchestration
│   ├── preprocessing/                 # Cleaning, tokenisation, optional spell-checking
│   ├── lemmatizers/                   # Three-tier LemmInflect-PTB + WordNet + NLTK fallback
│   ├── stopwords/                     # Configurable stop-word list (1,221 EN terms)
│   ├── encoding/                      # Shared vocabulary (<PAD>=0, <UNK>=1) & integer encoder
│   ├── vectorization/                 # Sparse BoW, smoothed IDF & L2-normalised TF-IDF
│   ├── pipeline/                      # Modular end-to-end execution orchestrator
│   ├── model/                         # DocumentSequence & SequenceVector data structures
│   ├── io/                            # .txt, .csv, .json, and manifest exporters
│   ├── ui/                            # Tkinter GUI with per-stage inspector & SAVE OPTIONS
│   └── utils/                         # Platform & resource utilities
├── benchmarks/                        # Reproducibility scripts & downstream miner
│   ├── verify_paper_evidence.py       # Offline auditor checking all tables, figures & hashes
│   ├── run_wprefixspan_downstream.py  # SPMF exporter & Java W-PrefixSpan runner
│   ├── benchmark_100x_lemmatisation.py# 100-run UD (GENTLE/EWT/PUD) & AGID benchmark
│   ├── prepare_corpora.py             # Downloader/slicer for the 7 public corpora
│   ├── benchmark_7corpora.py          # 7-corpus cross-system benchmark
│   ├── verify_reuter5k_determinism.py # 3-run cold SHA-256 determinism harness
│   ├── plot_figure3_100x.py           # 600 DPI Figure 3 generator (.png & .svg)
│   └── wprefixspan/                   # Standalone Java W-PrefixSpan source code (JDK 11+)
├── tests/                             # Live unittest suite (formulas, determinism, evidence)
├── figures/                           # Manuscript Figures 1–4 (.png; .svg for Fig. 1 & 3)
└── data/
    ├── Input/                         # Doc1, Doc2 (Scenarios 1–2) & reuter+50+50.zip (16.57 MB)
    └── Output/
        ├── AUDIT_VERIFICATION_REPORT.{md,json}
        ├── console_execution_log.txt  # UTF-8 readable log
        ├── run_manifest.json
        └── Paper_Evidence/            # Archived outputs, logs, JSONs, 3-run W-PrefixSpan & SHA256SUMS.txt
```

*(Note: Prebuilt Windows executable assets live in `release/` locally and are published via **GitHub Releases** rather than committed into the Git tree.)*

---

## Project Name & Licence

Official software name: **Doc2WSeq — Documents to Weighted Sequences**  
Released under the MIT License ([`Licence.txt`](Licence.txt) / [`LICENSE`](LICENSE)). Please include appropriate attribution to the Doc2WSeq manuscript and repository when using the software or generated weighted sequences in downstream WSPM studies.
