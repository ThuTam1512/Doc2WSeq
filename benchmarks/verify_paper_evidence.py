"""Portable paper evidence audit & reproducibility verifier for the Doc2WSeq Q1/SoftwareX repository."""

from __future__ import annotations

import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_wprefixspan_downstream import verify_archived_reuter5k


def main() -> int:
    out_root = REPO_ROOT / "data" / "Output"
    ev = out_root / "Paper_Evidence"
    figs = REPO_ROOT / "figures"

    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    def parse_vecs(path: pathlib.Path) -> dict[str, dict[str, tuple[float, ...]]]:
        res: dict[str, dict[str, tuple[float, ...]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith(("A\t", "B\t")):
                doc = "Doc1" if line[0] == "A" else "Doc2"
                res[doc] = {}
                for m in re.finditer(
                    r"<([^:>]+):TF=([0-9.]+)\|IDF=([0-9.]+)\|TFIDF_RAW=([0-9.]+)\|TFIDF_L2=([0-9.]+)>",
                    line,
                ):
                    res[doc][m.group(1)] = tuple(float(m.group(i)) for i in range(2, 6))
        return res

    # 1. Figures 1-4
    req_figs = [
        "Figure1_Architecture.png",
        "Figure1_Architecture.svg",
        "Figure2_GUI_ExecutionLog.png",
        "Figure2_GUI_Documents.png",
        "Figure3_LemmInflect_PTB_100x.png",
        "Figure3_LemmInflect_PTB_100x.svg",
        "Figure4_GUI_Documents_Reuter5000.png",
        "Figure4_GUI_ExecutionLog_Reuter5000.png",
    ]
    missing_figs = [f for f in req_figs if not (figs / f).exists()]
    add("Figures_1_to_4", not missing_figs, f"present={len(req_figs)-len(missing_figs)}/{len(req_figs)}")

    # 2. Scenario 1 & 2 (Tables 1-5)
    s1 = ev / "01_Scenarios_Tables1_to_5_Figure2"
    v1_1 = parse_vecs(s1 / "Scenario_1_1_Doc1" / "tfidf_vectors.txt")["Doc1"]
    v1_2 = parse_vecs(s1 / "Scenario_1_2_Doc2" / "tfidf_vectors.txt")["Doc2"]
    v2 = parse_vecs(s1 / "Scenario_2_Corpus_N2" / "tfidf_vectors.txt")

    t1 = (s1 / "Scenario_1_1_Doc1" / "token_sequences.txt").read_text(encoding="utf-8").split("\t")[1].split()
    t2 = (s1 / "Scenario_1_2_Doc2" / "token_sequences.txt").read_text(encoding="utf-8").split("\t")[1].split()
    add("Scenario1_Doc1_counts", len(t1) == 52 and len(set(t1)) == 46, f"retained={len(t1)}, unique={len(set(t1))}")
    add("Scenario1_Doc2_counts", len(t2) == 60 and len(set(t2)) == 46, f"retained={len(t2)}, unique={len(set(t2))}")
    add(
        "Tables_1_to_5_vectors",
        v1_1["commuter"] == (0.019231, 0.69897, 0.013442, 0.121268)
        and v1_1["traffic"] == (0.057692, 0.69897, 0.040325, 0.363803)
        and round(v1_2["internet"][3], 4) == 0.4903
        and round(v2["Doc1"]["internet"][3], 4) == 0.3126
        and round(v2["Doc1"]["traffic"][3], 4) == 0.3794,
        "S1 & S2 TF/IDF/Raw/L2 + L2 shifts exact match",
    )

    # 3. Table 6, Tables A1-A2, Figure 3 (100x across all 4 datasets & S1-S4)
    p100 = json.loads((ev / "02_Lemmatisation_Table6_Figure3_100x" / "results_100x_comparison.json").read_text(encoding="utf-8"))
    g = {r["model_key"]: r for r in p100["datasets"]["gentle"]}
    ewt = {r["model_key"]: r for r in p100["datasets"]["ewt"]}
    pud = {r["model_key"]: r for r in p100["datasets"]["pud"]}
    agid = {r["model_key"]: r for r in p100["datasets"]["agid"]}
    all_100x_det = all(
        r.get("deterministic_all_runs") is True
        for rows in p100["datasets"].values()
        for r in rows
    )
    add(
        "Table6_and_A1_A2_100x",
        p100["runs"] == 100
        and round(g["lemminflect_ptb"]["accuracy"]["accuracy_ci_pct"], 2) == 98.19
        and round(ewt["lemminflect_ptb"]["accuracy"]["accuracy_ci_pct"], 2) == 98.19
        and round(pud["lemminflect_ptb"]["accuracy"]["accuracy_ci_pct"], 2) == 99.23
        and round(agid["lemminflect_ptb"]["accuracy"]["overall_pct"], 2) == 97.41
        and all_100x_det,
        f"GENTLE={g['lemminflect_ptb']['accuracy']['accuracy_ci_pct']:.2f}%, EWT={ewt['lemminflect_ptb']['accuracy']['accuracy_ci_pct']:.2f}%, PUD={pud['lemminflect_ptb']['accuracy']['accuracy_ci_pct']:.2f}%, AGID={agid['lemminflect_ptb']['accuracy']['overall_pct']:.2f}%, det100x={all_100x_det}",
    )

    # 4. 7-corpora benchmark (Section 3.5.1)
    corp = json.loads((ev / "03_Seven_Corpora_Benchmark" / "doc2wseq_7corpora_ptb_results.json").read_text(encoding="utf-8"))
    by_ds: dict[str, dict[str, dict]] = {}
    for r in corp:
        by_ds.setdefault(r["dataset"], {})[r["model_key"]] = r
    trf_speedups = [m["spacy_trf"]["mean_seconds"] / m["lemminflect_ptb"]["mean_seconds"] for m in by_ds.values()]
    stz_speedups = [m["stanza_en"]["mean_seconds"] / m["lemminflect_ptb"]["mean_seconds"] for m in by_ds.values()]
    jacc_trf = [m["lemminflect_ptb"]["jaccard_vs_trf"] for m in by_ds.values()]
    vred = [m["lemminflect_ptb"]["vocab_reduction_pct"] for m in by_ds.values()]
    add(
        "SevenCorpora_Sec3_5_1",
        len(by_ds) == 7
        and round(min(trf_speedups), 1) == 11.2
        and round(max(trf_speedups), 1) == 40.5
        and round(min(jacc_trf), 2) == 92.23
        and round(max(jacc_trf), 2) == 95.69,
        f"n={len(by_ds)}, trf={min(trf_speedups):.1f}-{max(trf_speedups):.1f}x, stz={min(stz_speedups):.1f}-{max(stz_speedups):.1f}x, jacc={min(jacc_trf):.2f}-{max(jacc_trf):.2f}%, vred={min(vred):.2f}-{max(vred):.2f}%",
    )

    # 5. Reuter_50_50 5,000 docs (Tables 7-8) + full-position W-PrefixSpan source & Tables 9-10
    r5k_dir = ev / "04_Reuter50_50_5000docs_Tables7_to_10_Figure4"
    gui = json.loads((r5k_dir / "gui_run_summary.json").read_text(encoding="utf-8"))
    man = json.loads((out_root / "run_manifest.json").read_text(encoding="utf-8"))
    wp = verify_archived_reuter5k(r5k_dir, run_java_check=False)
    top10 = wp["top10_len2_table10"]
    top10_nr = wp["top10_len2_nonrep"]
    rank_inversion_ok = (
        top10[0]["tokens"] == ["year", "year"]
        and top10[0]["support"] == 2785
        and round(top10[0]["ws"], 6) == 0.546318
        and top10[4]["tokens"] == ["year", "company"]
        and top10[5]["tokens"] == ["percent", "year"]
        and top10[4]["support"] < top10[5]["support"]
        and top10[4]["ws"] > top10[5]["ws"]
        and top10_nr[0]["tokens"] == ["company", "year"]
        and top10_nr[0]["support"] == 2137
    )
    add(
        "Reuter5k_Tables7_to_10",
        man["corpus"]["documents"] == 5000
        and man["corpus"]["vocabulary_size"] == 39428
        and gui["gui_calculation_time_text"] == "56.14s"
        and wp["determinism_3of3"] is True
        and wp["weighted_total_patterns"] == 57820
        and wp["weighted_repeating_patterns"] == 27652
        and wp["weighted_non_repeating_patterns"] == 30168
        and wp["unweighted_total_patterns"] == 62695
        and wp["pruned_patterns"] == 5892
        and wp["promoted_patterns"] == 1017
        and wp["filtered_low_salience_patterns"] == 4875
        and rank_inversion_ok,
        f"det=True, W={wp['weighted_total_patterns']} vs U={wp['unweighted_total_patterns']} (-{wp['filtered_low_salience_patterns']}; -{wp['pruned_patterns']}/+{wp['promoted_patterns']}), top1={top10[0]['tokens']} sup={top10[0]['support']} WS={top10[0]['ws']:.6f}",
    )

    # 6. Downstream W-PrefixSpan Java source & unit tests presence
    java_files = list((REPO_ROOT / "benchmarks" / "wprefixspan" / "src").rglob("*.java"))
    test_files = list((REPO_ROOT / "tests").glob("test_*.py"))
    add(
        "Downstream_Java_and_Tests",
        len(java_files) == 6 and len(test_files) >= 3,
        f"java_sources={len(java_files)}, test_suites={len(test_files)}",
    )

    all_ok = all(ok for _, ok, _ in checks)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:26s} -> {detail}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
