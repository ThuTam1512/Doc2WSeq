# Reuter_50_50 (5,000 Documents) & Downstream Full-Position W-PrefixSpan Evidence (Tables 7–10, Figure 4)

- **GUI Run (`Figure 4`)**: `5,000` docs, vocab `39,428` (`39,426` active), calculation time `56.14s`, status `Completed (58s)`
- **3-Run Determinism (`Table 8`)**: `determinism_3of3 = True` across canonical payload, vocabulary map, all Doc2WSeq outputs, full-position SPMF exports (`db_fullpos.txt`, `1,330,825` ordered positions), corpus-mean L2 global weights (`w_L2_txt_mean.txt`, computed from 6-decimal per-document `tfidf_l2` and formatted to 8 decimals), and mined `W-PrefixSpan` patterns (`minWS = 0.05`)

## Table 7 — Three-Run Stage Timings & Export Totals

| Run | Preprocess (s) | Tokenise (s) | Lemmatise (s) | Stopword (s) | Encode (s) | BoW (s) | TF-IDF (s) | Package (s) | Total Exec (s) | Active Vocab | Retained Pos. (`db_fullpos`) | Unique Doc–Term Pairs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1 | 3.39 | 2.01 | 59.21 | 0.20 | 0.55 | 0.16 | 0.35 | 0.20 | 66.38 | 39,426 | 1,330,825 | 848,923 |
| Run 2 | 3.34 | 1.93 | 58.38 | 0.21 | 0.56 | 0.16 | 0.37 | 0.20 | 65.48 | 39,426 | 1,330,825 | 848,923 |
| Run 3 | 3.37 | 1.95 | 58.74 | 0.21 | 0.56 | 0.17 | 0.35 | 0.20 | 65.87 | 39,426 | 1,330,825 | 848,923 |

## Table 8 — Identical 3/3 SHA-256 Digests (`run_1` == `run_2` == `run_3`)

| Artefact | Identical (3/3) | SHA-256 Digest |
| :--- | :---: | :--- |
| `documents_canonical_sha256` | `True` | `818d353a25060e4e3b244fc5bc6673be818b93e6d87ae9ab1625729f842312cd` |
| `vocab_mapping_sha256` | `True` | `a787d11e2137ea4c69f543340ca3f3fdf7b1a3bc840ee9f9b045aaf94c87b83a` |
| `token_id_sequences.txt` | `True` | `43cdba192a65c9322dae85b34a5a772cf9e5982b6f49cc64e955da10d5ad349e` |
| `tfidf_vectors.txt` | `True` | `dd35f172567b004816dbb7797b05c650288f63dd3f593e0a3b262d8da956ff69` |
| `bow_vectors.txt` | `True` | `32a4c120be099064bae678c1f9a53d9759118c78193c39981b4f2e694ff09e91` |
| `token_sequences.txt` | `True` | `5669094a9234990f79f6b87363573b71565c75e115c535ca7f733f69846f1010` |
| `token_sequences.csv` | `True` | `5a812b06d03945a415decf7d92abb8853e0114a59b4f90745090ddebe95dfa91` |
| `token_sequences.json` | `True` | `d58701fb8721889f4f4769a9700540173c83eb3fdbab5e9a47bcfd839aa24276` |
| `tfidf_tokens_full.txt` | `True` | `0088697fbe66f5aa47b2e5cfe00c5e0ec55d3c98552cbf02b7fd82f2e00b99df` |
| `db_fullpos.txt` (`1,330,825` pos., no dedup) | `True` | `8fdf7e96e68520cb9c62e8125aac94e0f2694446de08416dcf8a4ea72cc81ec7` |
| `w_L2_txt_mean.txt` (mean L2, 8-dec from 6-dec) | `True` | `1c0213d86c4513ed1d267fe7a6b5bef7e0ecc5837c710f4688c7b6ade9b54357` |
| `patterns_0.05.txt` (`57,820` patterns) | `True` | `68fac94261f51d18f2b46d67aafdfb81d54a8163c19e9912ff26df7da58b2ccb` |
| `patterns_unweighted_0.05.txt` (`62,695` patterns, Run 1) | — | `fc0fb0409154a6c3caa7307289eafef4c476e8d4d49220738d37bf8ad1577b33` |

## Table 9 — Full-Position Weighted vs. Unweighted W-PrefixSpan (`minWS = 0.05`, no length cap)

*(Sequence weight in `ClickstreamDatabase.java`: `cw_i = sum_{a in S_i} w(a) / |S_i|` over all `1,330,825` retained positions.)*

| Mode | Total Weight ($CDB_w$) | Frequent Patterns | Repeat / Non-Repeat | `maxLen` | Runtime (ms) | Peak RAM (MB) | Effect vs. Unweighted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weighted (mean L2, 8-dec)** | `336.009789` | **57,820** | 27,652 / 30,168 | 14 | 11,617 / 11,782 / 11,749 | 120.72 / 121.43 / 121.06 | **−5,892 pruned / +1,017 promoted / −4,875 net (−7.78%)** |
| **Unweighted ($w_i = 1.0$)** | `5,000.000000` | **62,695** | 30,044 / 32,651 | 14 | 12,346 | 133.70 | Baseline |

Length distribution (`patterns_0.05.txt`, `57,820` total): `{1: 695, 2: 9115, 3: 18822, 4: 16749, 5: 7005, 6: 1719, 7: 1169, 8: 1024, 9: 729, 10: 461, 11: 238, 12: 79, 13: 14, 14: 1}`.

## Table 10 — Top-10 Weighted Sequential Patterns (`length = 2`, ALL)

| Rank | Pattern Tokens | Token IDs | Sequential Support (`sup`) | Weighted Support (`WS`) | Unweighted Support (`WS_unw`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `year -> year` | `(271, 271)` | 2,785 | 0.546318 | 0.557000 |
| 2 | `company -> company` | `(12, 12)` | 2,341 | 0.472475 | 0.468200 |
| 3 | `company -> year` | `(12, 271)` | 2,137 | 0.424959 | 0.427400 |
| 4 | `percent -> percent` | `(414, 414)` | 2,115 | 0.414441 | 0.423000 |
| 5 | `year -> company` | `(271, 12)` | 2,077 | 0.411620 | 0.415400 |
| 6 | `percent -> year` | `(414, 271)` | 2,087 | 0.407158 | 0.417400 |
| 7 | `year -> percent` | `(271, 414)` | 2,052 | 0.398469 | 0.410400 |
| 8 | `million -> million` | `(42, 42)` | 1,977 | 0.394144 | 0.395400 |
| 9 | `million -> year` | `(42, 271)` | 1,954 | 0.388061 | 0.390800 |
| 10 | `year -> million` | `(271, 42)` | 1,866 | 0.369307 | 0.373200 |

*(Top-5 non-repeating `length = 2`: `company -> year` (`sup=2,137`, `WS=0.424959`), `year -> company` (`2,077`, `0.411620`), `percent -> year` (`2,087`, `0.407158`), `year -> percent` (`2,052`, `0.398469`), `million -> year` (`1,954`, `0.388061`). Note the rank inversion between #5 `year -> company` (`sup=2,077 < 2,087`) and #6 `percent -> year` (`sup=2,087`).)*
