# Doc2WSeq Paper Scientific Evidence Audit Report

- **Overall Audit Status**: PASS (All verified checks passed)
- **Root Verified Dataset Output (`data/Output/`)**: 5,000 `Reuter_50_50` documents, 39,428 vocabulary tokens (`39,426` active BoW/TF-IDF features), 1,330,825 retained token positions (`848,923` unique doc–term pairs).

## Automated Verification Checks
| Check | Status | Verified Details |
| :--- | :---: | :--- |
| `Scenario1_Doc1_counts` | PASS | len=52, uniq=46 |
| `Scenario1_Doc2_counts` | PASS | len=60, uniq=46 |
| `Table1_Doc1_commuter_traffic` | PASS | commuter=(0.019231, 0.69897, 0.013442, 0.121268), traffic=(0.057692, 0.69897, 0.040325, 0.363803) |
| `Table4_S2_Doc1_internet_traffic` | PASS | S2 Doc1 internet=(0.057692, 0.823909, 0.047533, 0.312551), traffic=(0.057692, 1.0, 0.057692, 0.379352) |
| `Table5c_L2_shifts` | PASS | S1->S2 L2 verified |
| `Table6_100x_S1_S4` | PASS | 100x GENTLE S1-S4 exact match |
| `SevenCorpora_ranges` | PASS | trf=11.2-40.5x, stanza=8.3-36.3x, jaccard=92.23-95.69%, vred=9.15-16.64% |
| `Reuter5k_Output_SHA256` | PASS | docs=5000, sha=43cdba192a65c932,dd35f172567b0048,32a4c1205b3e6c95 |
| `Reuter5k_GUI_and_3Runs_Tables7_to_10` | PASS | gui=56.14s, det=True (3/3), fullpos `db_fullpos.txt` (`1,330,825` pos, `8fdf7e96`), `w_L2_txt_mean.txt` (`mean L2, 8-dec from 6-dec`, `1c0213d8`), `W=57,820` (`68fac942`) vs `U=62,695` (`fc0fb040`; `−5,892 / +1,017 / −4,875`), top1=`year -> year` (`sup=2,785`, `WS=0.546318`) |

## Evidence Directory Map (`data/Output/Paper_Evidence/`)
- `01_Scenarios_Tables1_to_5_Figure2/`: Scenario 1 (`Doc1`, `Doc2`), Scenario 2 (`N=2`), GUI screenshots (`Figure 2`), plus `Diagnostic_DuplicateFile_Scenerio2_N3` explaining the duplicate input file.
- `02_Lemmatisation_Table6_Figure3_100x/`: 100-run GENTLE/EWT/PUD/AGID JSON & Excel results plus 600 DPI `Figure 3` PNG/SVG.
- `03_Seven_Corpora_Benchmark/`: `doc2wseq_7corpora_ptb_results.json` across 7 public corpora.
- `04_Reuter50_50_5000docs_Tables7_to_10_Figure4/`: 5,000-doc live GUI run (`Figure 4`, `56.14s`), `summary_5000_3runs.json`, `vocab_id_to_token.json`, `wprefixspan_top10_table10.json`, and 3-run full-position `W-PrefixSpan` outputs (`db_fullpos.txt`, `w_L2_txt_mean.txt`, `patterns_0.05.txt`, `patterns_unweighted_0.05.txt`).
