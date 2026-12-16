# 100-Run Lemmatisation Benchmark Summary (Table 6, Tables A1–A2, Figure 3)

- **Runs per configuration**: `100` (plus 1 excluded warm-up pass)
- **Batch size**: `256` | **Workers**: `1`

## UD English-GENTLE (1,334 sentences / 17,799 tokens; Table 6 & Figure 3)

| System | All-token CI (%) | Content-word CI (%) | Mean ± SD (s) | Throughput (tok/s) | Avg. CPU (% 1 core) | Peak RSS (MiB) | 100/100 Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lemminflect_ptb` | 98.19% | 96.70% | 1.5830 ± 0.4424 | 11,243.54 | 105.55% | 625.58 | `True` |
| `spacy_sm` | 97.11% | 95.55% | 1.1392 ± 0.5706 | 15,624.77 | 103.63% | 437.21 | `True` |
| `nltk_wn` | 94.11% | 92.46% | 0.8436 ± 0.0540 | 21,099.82 | 98.00% | 362.45 | `True` |
| `stanza_corenlp` | 96.67% | 96.40% | 1.9944 ± 0.1492 | 8,924.33 | 120.83% | 757.44 | `True` |

## UD English-EWT (Table A1)

| System | All-token CI (%) | Content-word CI (%) | Mean ± SD (s) | Throughput (tok/s) | Avg. CPU (% 1 core) | Peak RSS (MiB) | 100/100 Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lemminflect_ptb` | 98.19% | 96.91% | 1.8767 ± 0.7000 | 13,371.29 | 109.53% | 625.70 | `True` |
| `spacy_sm` | 97.14% | 96.27% | 1.2483 ± 0.0129 | 20,102.54 | 103.88% | 434.00 | `True` |
| `nltk_wn` | 94.81% | 94.77% | 0.4390 ± 0.0159 | 57,155.75 | 100.40% | 363.65 | `True` |
| `stanza_corenlp` | 97.53% | 97.29% | 0.9505 ± 0.0383 | 26,400.81 | 103.97% | 704.64 | `True` |

## UD English-PUD (Table A1)

| System | All-token CI (%) | Content-word CI (%) | Mean ± SD (s) | Throughput (tok/s) | Avg. CPU (% 1 core) | Peak RSS (MiB) | 100/100 Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lemminflect_ptb` | 99.23% | 98.65% | 0.5259 ± 0.0143 | 40,272.03 | 112.39% | 644.44 | `True` |
| `spacy_sm` | 97.96% | 97.85% | 1.1926 ± 0.0102 | 17,759.53 | 104.54% | 451.27 | `True` |
| `nltk_wn` | 96.70% | 96.57% | 0.3629 ± 0.0136 | 58,361.32 | 100.49% | 362.99 | `True` |
| `stanza_corenlp` | 97.62% | 98.05% | 0.6642 ± 0.0374 | 31,889.81 | 108.45% | 710.33 | `True` |

## AGID Lexicon (142,016 inflections; Table A2)

| System | Overall (%) | Verb (%) | Noun (%) | Adj/Adv (%) | Mean ± SD (s) | Peak RSS (MiB) | 100/100 Det. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lemminflect_ptb` | 97.41% | 97.37% | 97.28% | 98.12% | 2.9673 ± 0.0593 | 582.54 | `True` |
| `spacy_sm` | 80.73% | 79.83% | 87.02% | 52.53% | 61.3799 ± 20.1785 | 530.91 | `True` |
| `nltk_wn` | 51.35% | 52.22% | 52.40% | 43.73% | 0.4334 ± 0.0663 | 406.17 | `True` |
| `stanza_corenlp` | 91.16% | 93.23% | 94.43% | 69.15% | 2.2348 ± 0.0980 | 969.13 | `True` |
