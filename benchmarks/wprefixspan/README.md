# Downstream W-PrefixSpan Pattern Miner (Java)

Standalone Java implementation of **W-PrefixSpan** (weighted sequential pattern mining; cf. Huynh et al., *Expert Systems with Applications*, 2020, referenced in `src/database/ActionWeightTable.java`) located under `benchmarks/wprefixspan/` and used in Section `3.6` (`Table 7` of the manuscript; archived folder `Tables 7–10`) to validate Doc2WSeq's weighted sequences.

## Source Files (`src/`)
- `MainTest_WPrefixSpan.java` — CLI benchmark runner reporting runtime, frequent pattern count, throughput, and peak heap RAM
- `algorithm/AlgoWPrefixSpan.java` — Prefix-projected weighted sequential pattern mining algorithm
- `database/ClickstreamDatabase.java` — Two-pass SPMF sequence loader and sequence-weight accumulator ($CDB_w = \sum_i \mathrm{cw}_i$, where $\mathrm{cw}_i = \frac{1}{|S_i|}\sum_{a \in S_i} w(a)$ across all retained positions including repetitions)
- `database/ActionWeightTable.java` — Flat `double[]` token-weight lookup loader
- `util/AsyncPatternSink.java` — Zero-allocation `FileChannel` pattern writer (`<items> -1 #SUP: <sup > #WS: <ws>`)
- `util/MemorySampler.java` — Daemon heap sampler (`5 ms` granularity)

> **Output format note:** In `AlgoWPrefixSpan.java` line 80, the `#SUP:` field is written as placeholder `0` because the miner tracks weighted support (`#WS:`). Exact integer ordered-subsequence document supports (`sup`) reported in tables and summaries are computed by `compute_seq_supports()` in `benchmarks/run_wprefixspan_downstream.py`.

## Compilation & Standalone Usage (JDK 11+)

```powershell
# Compile
javac -encoding UTF-8 -d bin src\MainTest_WPrefixSpan.java src\algorithm\AlgoWPrefixSpan.java src\database\ClickstreamDatabase.java src\database\ActionWeightTable.java src\util\AsyncPatternSink.java src\util\MemorySampler.java

# Run (order- & repetition-preserving full-position sequences, corpus-mean L2 weights computed from 6-decimal per-doc scores and formatted to 8 decimals)
java -cp bin MainTest_WPrefixSpan db_fullpos.txt w_L2_txt_mean.txt 0.05 patterns_0.05.txt 1
java -cp bin MainTest_WPrefixSpan db_fullpos.txt w_unweighted.txt 0.05 patterns_unweighted_0.05.txt 1
# Or compile & run automatically from the repository root (works even if bin/ does not exist yet):
python benchmarks/run_wprefixspan_downstream.py --verify-archived --java-recheck
```
