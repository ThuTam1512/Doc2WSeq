"""Portable Doc2WSeq -> SPMF & W-PrefixSpan downstream mining and verification runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
WPREFIX_ROOT = REPO_ROOT / "benchmarks" / "wprefixspan"
WPREFIX_SRC = WPREFIX_ROOT / "src"
WPREFIX_BIN = WPREFIX_ROOT / "bin"
DEFAULT_R5K_EVIDENCE = (
    REPO_ROOT
    / "data"
    / "Output"
    / "Paper_Evidence"
    / "04_Reuter50_50_5000docs_Tables7_to_10_Figure4"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_spmf_fullpos_and_weights(
    payload_path: Path,
    db_out: Path,
    weight_out: Path,
    unweighted_out: Path | None = None,
) -> Tuple[Dict[int, str], Dict[str, int]]:
    """Exports Doc2WSeq documents_payload.json to order- & repetition-preserving SPMF sequences and corpus-mean L2 weights (computed from 6-decimal per-document tfidf_l2, formatted to 8 decimals)."""
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    docs = payload["documents"]
    id_to_tok: Dict[int, str] = {}
    weight_sums: Dict[int, float] = defaultdict(float)
    doc_freq: Dict[int, int] = defaultdict(int)
    non_empty_docs = 0
    total_positions = 0
    unique_doc_term_pairs = 0

    db_out.parent.mkdir(parents=True, exist_ok=True)
    with db_out.open("w", encoding="utf-8", newline="\n") as fdb:
        for d in docs:
            raw_ids = [int(x) for x in d["token_id_list"] if int(x) > 0]
            if not raw_ids:
                continue
            non_empty_docs += 1
            total_positions += len(raw_ids)
            unique_doc_term_pairs += len(set(raw_ids))
            fdb.write(" ".join(f"{x} -1" for x in raw_ids) + " -2\n")

            for item in d["tfidf"]:
                tid = int(item["token_id"])
                id_to_tok[tid] = str(item["token"])
                val = float(item["tfidf_l2"])
                weight_sums[tid] += val
                doc_freq[tid] += 1

    with weight_out.open("w", encoding="utf-8", newline="\n") as fw:
        for tid in sorted(weight_sums):
            mw = weight_sums[tid] / doc_freq[tid]
            fw.write(f"{tid} {mw:.8f}\n")

    if unweighted_out is not None:
        with unweighted_out.open("w", encoding="utf-8", newline="\n") as fuw:
            for tid in sorted(weight_sums):
                fuw.write(f"{tid} 1.00000000\n")

    stats = {
        "non_empty_docs": non_empty_docs,
        "total_positions": total_positions,
        "unique_doc_term_pairs": unique_doc_term_pairs,
        "active_vocab": len(weight_sums),
    }
    return id_to_tok, stats


# Backwards-compatible alias removed? Keep clear error-free name for any external imports.
export_spmf_dedup_and_weights = export_spmf_fullpos_and_weights


def parse_pattern_file(pat_file: Path, id_to_tok: Dict[int, str] | None = None) -> Dict[str, object]:
    """Parses SPMF W-PrefixSpan patterns (#SUP / #WS) and calculates canonical digest."""
    total = 0
    rep_count = 0
    len_counts: Counter[int] = Counter()
    len2_items: List[Tuple[List[int], List[str], float]] = []
    len2_nonrep_items: List[Tuple[List[int], List[str], float]] = []
    patterns_map: Dict[Tuple[int, ...], float] = {}
    canonical_lines: List[str] = []

    with pat_file.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            total += 1
            canonical_lines.append(line)
            left, right = line.split("#SUP:", 1)
            ids = tuple(int(x) for x in left.strip().split() if x != "-1")
            ws_val = float(right.split("#WS:", 1)[1].strip())
            toks = [id_to_tok.get(i, f"<ID:{i}>") for i in ids] if id_to_tok else [str(i) for i in ids]
            len_counts[len(ids)] += 1
            is_rep = len(ids) != len(set(ids))
            if is_rep:
                rep_count += 1
            patterns_map[ids] = ws_val
            if len(ids) == 2:
                len2_items.append((list(ids), toks, ws_val))
                if not is_rep:
                    len2_nonrep_items.append((list(ids), toks, ws_val))

    canonical_lines.sort()
    canon_sha = hashlib.sha256("\n".join(canonical_lines).encode("utf-8")).hexdigest()
    len2_items.sort(key=lambda x: (-x[2], x[0]))
    len2_nonrep_items.sort(key=lambda x: (-x[2], x[0]))
    return {
        "total_patterns": total,
        "repeating_patterns": rep_count,
        "non_repeating_patterns": total - rep_count,
        "max_length": max(len_counts) if len_counts else 0,
        "len_counts": {str(k): len_counts[k] for k in sorted(len_counts)},
        "canonical_sha256": canon_sha,
        "raw_sha256": sha256_file(pat_file),
        "top_len2": [{"ids": ids, "tokens": toks, "ws": ws} for ids, toks, ws in len2_items[:15]],
        "top_len2_nonrep": [{"ids": ids, "tokens": toks, "ws": ws} for ids, toks, ws in len2_nonrep_items[:15]],
        "patterns_map": patterns_map,
    }


def _contains_ordered_subseq(seq: List[int], pattern: Tuple[int, ...]) -> bool:
    pos = 0
    k = len(pattern)
    for tok in seq:
        if tok == pattern[pos]:
            pos += 1
            if pos == k:
                return True
    return False


def compute_seq_supports(db_path: Path, candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Computes exact ordered-subsequence document support in db_fullpos.txt (supports repeated items)."""
    seqs: List[List[int]] = []
    seq_sets: List[Set[int]] = []
    with db_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            arr = [int(tok) for tok in line.split() if tok not in {"-1", "-2"}]
            seqs.append(arr)
            seq_sets.append(set(arr))

    enriched: List[Dict[str, object]] = []
    for item in candidates:
        pat = tuple(int(x) for x in item["ids"])
        uniq = set(pat)
        sup = sum(1 for seq, sset in zip(seqs, seq_sets) if uniq.issubset(sset) and _contains_ordered_subseq(seq, pat))
        enriched.append({**item, "support": sup})
    return enriched


def find_java_tools() -> Tuple[str | None, str | None]:
    java_exe = shutil.which("java")
    javac_exe = shutil.which("javac")
    if java_exe and javac_exe:
        return java_exe, javac_exe
    for env_var in ("JAVA_HOME",):
        base = os.environ.get(env_var)
        if base:
            j = Path(base) / "bin" / ("java.exe" if os.name == "nt" else "java")
            jc = Path(base) / "bin" / ("javac.exe" if os.name == "nt" else "javac")
            if j.exists() and jc.exists():
                return str(j), str(jc)
    return java_exe, javac_exe


def ensure_compiled(javac_exe: str) -> Path:
    WPREFIX_BIN.mkdir(parents=True, exist_ok=True)
    sources = sorted(str(p) for p in WPREFIX_SRC.rglob("*.java"))
    subprocess.run([javac_exe, "-encoding", "UTF-8", "-d", str(WPREFIX_BIN), *sources], check=True)
    return WPREFIX_BIN


def run_java_wprefixspan(
    java_exe: str,
    db_path: Path,
    weight_path: Path,
    out_path: Path,
    min_ws: float = 0.05,
    threads: int = 1,
) -> Dict[str, object]:
    cmd = [
        java_exe,
        "-cp",
        str(WPREFIX_BIN),
        "MainTest_WPrefixSpan",
        str(db_path),
        str(weight_path),
        str(min_ws),
        str(out_path),
        str(threads),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    info: Dict[str, object] = {"raw_stdout": proc.stdout.strip()}
    for line in proc.stdout.splitlines():
        s = line.strip()
        if "Runtime" in s:
            m = re.search(r"([\d,]+)\s*ms", s)
            if m:
                info["runtime_ms"] = int(m.group(1).replace(",", ""))
        elif "Frequent patterns" in s:
            m = re.search(r":\s*([\d,]+)", s)
            if m:
                info["java_patterns"] = int(m.group(1).replace(",", ""))
        elif "Peak RAM" in s:
            m = re.search(r"([\d.]+)\s*MB", s)
            if m:
                info["peak_ram_mb"] = float(m.group(1))
        elif "CDB_w" in s:
            m = re.search(r"CDB_w\s*=\s*([\d.]+)", s)
            if m:
                info["cdb_w_str"] = m.group(1)
    return info


def verify_archived_reuter5k(ev_dir: Path, run_java_check: bool = False) -> Dict[str, object]:
    """Audits archived 3-run full-position W-PrefixSpan outputs and computes Table 7/9/10 statistics."""
    runs_dir = ev_dir / "WPrefixSpan_3Runs"
    sum_path = ev_dir / "summary_5000_3runs.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))

    id_to_tok: Dict[int, str] = {}
    vocab_path = ev_dir / "vocab_id_to_token.json"
    if vocab_path.exists():
        raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        id_to_tok = {int(k): str(v) for k, v in raw_vocab.items()}

    parsed_runs = []
    for r in (1, 2, 3):
        rdir = runs_dir / f"run_{r}"
        meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        pinfo = parse_pattern_file(rdir / "patterns_0.05.txt", id_to_tok)
        parsed_runs.append((r, rdir, meta, pinfo))

    r1_dir = runs_dir / "run_1"
    r1_pinfo = parsed_runs[0][3]
    unw_pinfo = parse_pattern_file(r1_dir / "patterns_unweighted_0.05.txt", id_to_tok)
    top10_with_sup = compute_seq_supports(r1_dir / "db_fullpos.txt", r1_pinfo["top_len2"][:10])
    top10_nonrep_with_sup = compute_seq_supports(r1_dir / "db_fullpos.txt", r1_pinfo["top_len2_nonrep"][:10])
    unw_map = unw_pinfo["patterns_map"]
    for item in top10_with_sup:
        item["unweighted_ws"] = unw_map.get(tuple(item["ids"]))
    for item in top10_nonrep_with_sup:
        item["unweighted_ws"] = unw_map.get(tuple(item["ids"]))

    w_keys = set(r1_pinfo["patterns_map"].keys())
    u_keys = set(unw_map.keys())
    pruned_cnt = len(u_keys - w_keys)
    promoted_cnt = len(w_keys - u_keys)

    det_db = len({sha256_file(d / "db_fullpos.txt") for _, d, _, _ in parsed_runs}) == 1
    det_w = len({sha256_file(d / "w_L2_txt_mean.txt") for _, d, _, _ in parsed_runs}) == 1
    det_pat = len({p["canonical_sha256"] for _, _, _, p in parsed_runs}) == 1
    filtered_cnt = unw_pinfo["total_patterns"] - r1_pinfo["total_patterns"]

    java_recheck = None
    if run_java_check:
        java_exe, javac_exe = find_java_tools()
        if java_exe and javac_exe:
            ensure_compiled(javac_exe)
            tmp_out = ev_dir / "_tmp_wprefixspan_verify.txt"
            try:
                java_recheck = run_java_wprefixspan(
                    java_exe,
                    r1_dir / "db_fullpos.txt",
                    r1_dir / "w_L2_txt_mean.txt",
                    tmp_out,
                    min_ws=0.05,
                    threads=1,
                )
                recheck_canon = parse_pattern_file(tmp_out)["canonical_sha256"]
                java_recheck["canonical_sha256_matches_archive"] = (
                    recheck_canon == r1_pinfo["canonical_sha256"]
                )
            finally:
                if tmp_out.exists():
                    tmp_out.unlink()

    report = {
        "input_mode": "fullpos_no_dedup_6dec_mean_l2",
        "determinism_3of3": bool(summary["determinism_3of3"] and det_db and det_w and det_pat),
        "weighted_total_patterns": r1_pinfo["total_patterns"],
        "weighted_repeating_patterns": r1_pinfo["repeating_patterns"],
        "weighted_non_repeating_patterns": r1_pinfo["non_repeating_patterns"],
        "weighted_max_length": r1_pinfo["max_length"],
        "weighted_len_counts": r1_pinfo["len_counts"],
        "unweighted_total_patterns": unw_pinfo["total_patterns"],
        "unweighted_repeating_patterns": unw_pinfo["repeating_patterns"],
        "unweighted_non_repeating_patterns": unw_pinfo["non_repeating_patterns"],
        "pruned_patterns": pruned_cnt,
        "promoted_patterns": promoted_cnt,
        "filtered_low_salience_patterns": filtered_cnt,
        "cdb_w": summary["runs"][0]["java_info"]["cdb_w_str"],
        "sha256_prefixes": {
            "db_fullpos.txt": sha256_file(r1_dir / "db_fullpos.txt")[:8],
            "w_L2_txt_mean.txt": sha256_file(r1_dir / "w_L2_txt_mean.txt")[:8],
            "patterns_0.05.txt": sha256_file(r1_dir / "patterns_0.05.txt")[:8],
            "patterns_unweighted_0.05.txt": sha256_file(r1_dir / "patterns_unweighted_0.05.txt")[:8],
        },
        "top10_len2_table10": top10_with_sup,
        "top10_len2_nonrep": top10_nonrep_with_sup,
        "java_recheck": java_recheck,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Doc2WSeq -> W-PrefixSpan export and verification tool.")
    parser.add_argument("--verify-archived", action="store_true", help="Verify archived 5,000-doc 3-run W-PrefixSpan outputs.")
    parser.add_argument("--java-recheck", action="store_true", help="Re-execute Java W-PrefixSpan on archived run_1 if JDK is available.")
    parser.add_argument("--payload", type=Path, default=None, help="Path to Doc2WSeq documents_payload.json for live mining.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for live W-PrefixSpan mining.")
    parser.add_argument("--min-ws", type=float, default=0.05, help="Minimum weighted support threshold (default: 0.05).")
    parser.add_argument("--write-summary", type=Path, default=None, help="Optional JSON path to save Table 9/10 summary.")
    args = parser.parse_args()

    if args.payload is not None:
        out_dir = args.out_dir or (args.payload.parent / "wprefixspan_out")
        db_out = out_dir / "db_fullpos.txt"
        w_out = out_dir / "w_L2_txt_mean.txt"
        unw_out = out_dir / "w_unweighted.txt"
        id_to_tok, stats = export_spmf_fullpos_and_weights(args.payload, db_out, w_out, unw_out)
        print(f"Exported SPMF DB & weights -> {out_dir} | {stats}")

        java_exe, javac_exe = find_java_tools()
        if not (java_exe and javac_exe):
            print("[WARN] java/javac not found on PATH; SPMF files exported, skipping Java mining.")
            return 0
        ensure_compiled(javac_exe)
        pat_w = out_dir / f"patterns_{args.min_ws}.txt"
        pat_u = out_dir / f"patterns_unweighted_{args.min_ws}.txt"
        res_w = run_java_wprefixspan(java_exe, db_out, w_out, pat_w, min_ws=args.min_ws, threads=1)
        res_u = run_java_wprefixspan(java_exe, db_out, unw_out, pat_u, min_ws=args.min_ws, threads=1)
        pinfo = parse_pattern_file(pat_w, id_to_tok)
        pinfo.pop("patterns_map", None)
        pinfo["top_len2"] = compute_seq_supports(db_out, pinfo["top_len2"][:10])
        print(json.dumps({"export_stats": stats, "weighted": res_w, "unweighted": res_u, "patterns": pinfo}, indent=2))
        return 0

    report = verify_archived_reuter5k(DEFAULT_R5K_EVIDENCE, run_java_check=args.java_recheck)
    if args.write_summary is not None:
        args.write_summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
