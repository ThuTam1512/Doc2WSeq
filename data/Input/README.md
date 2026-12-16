# Paper Sample Inputs & Benchmark Archive

This directory contains the illustrative inputs used in the *SoftwareX* manuscript together with the archived **Reuter_50_50** benchmark archive:

- **Scenario 1 (`Doc1`, Tables 2–3)**: select `data/Input/A` (1 document, 52 retained tokens, 46 active vocab terms).
- **Scenario 1 (`Doc2`, Table 3)**: select `data/Input/B` (1 document, 60 retained tokens, 46 active vocab terms).
  - *Label note:* Running a leaf folder (`A/` or `B/`) directly assigns label `"news"` by default; all tokens, IDs, BoW counts, and TF-IDF weights match `Tables 2–3` identically.
- **Scenario 2 (Corpus Mode, Table 4)**: select `data/Input` directly (2 documents across `A/` and `B/`, shared vocabulary of 88 tokens / 86 active terms).

## Bundled `Reuter_50_50` Benchmark Archive (`Table 7` & `Figure 4`)

- **File**: `data/Input/reuter+50+50.zip` (`17,379,988` bytes / `16.57 MB`)
- **SHA-256**: `af5ad0eddbcf3825305ce600f7da80ea2d30b5360c8fac166e14d225658bdb01`
- **Source attribution**: UCI Machine Learning Repository, `Reuter_50_50` (`doi: 10.24432/C5DS42`) — derived from Reuters Corpus Volume I (RCV1, CCAT category).
- **Archive layout**:
  - `reuter+50+50/C50train/` — `2,500` `.txt` files (`50` authors × `50` files)
  - `reuter+50+50/C50test/` — `2,500` `.txt` files (`50` authors × `50` files)
  - `reuter+50+50/Combined/` — `5,000` `.txt` files (combined unprefixed copy)
- **Exact reproducibility**: To reproduce the exact manuscript token-ID order and SHA-256 digests (`818d353a*`, `a787d11e*`, `32a4c120`, `dd35f172`, `8fdf7e96`, `1c0213d8`, `68fac942`), run the harness directly on the ZIP archive (it extracts only `C50train/` + `C50test/` with `C50train_` / `C50test_` filename prefixes and skips `Combined/`):

```powershell
python benchmarks/verify_reuter5k_determinism.py --zip-path data\Input\reuter+50+50.zip --out-root tmp\reuter5k_runs --min-ws 0.05
```

> **Note on file variant:** This archived copy contains the original `C50test/AaronPressman/42764newsML.txt` (`6,437` bytes, SHA-256 `1295f111...`, retaining `favour`/`programmes`) used to generate the published hashes. Always extract `C50train/` + `C50test/` with split prefixes rather than running `Combined/` directly, otherwise first-appearance vocabulary IDs will shift. Ensure NLTK's `wordnet` corpus is installed (`python -m nltk.downloader wordnet`) when running from source.
