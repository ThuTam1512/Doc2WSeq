"""Portable 3-run SHA-256 determinism & W-PrefixSpan reproducibility runner for Reuter_50_50 (Tables 7-10)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_wprefixspan_downstream import (
    compute_seq_supports,
    ensure_compiled,
    export_spmf_dedup_and_weights,
    find_java_tools,
    parse_pattern_file,
    run_java_wprefixspan,
    sha256_file,
    verify_archived_reuter5k,
)

ARCHIVED_R5K = (
    REPO_ROOT
    / "data"
    / "Output"
    / "Paper_Evidence"
    / "04_Reuter50_50_5000docs_Tables7_to_10_Figure4"
)


def prepare_reuter_zip(zip_path: Path, corpus_dir: Path) -> Path:
    if corpus_dir.exists() and sum(1 for _ in corpus_dir.rglob("*.txt")) == 5000:
        return corpus_dir
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".txt"):
                continue
            parts = Path(info.filename).parts
            split_idx = next((i for i, part in enumerate(parts) if part in {"C50train", "C50test"}), None)
            if split_idx is not None and len(parts) >= split_idx + 3:
                split_name, author, fname = parts[split_idx], parts[split_idx + 1], parts[-1]
                out_author = corpus_dir / author
                out_author.mkdir(parents=True, exist_ok=True)
                (out_author / f"{split_name}_{fname}").write_bytes(zf.read(info.filename))
    return corpus_dir


def canonical_payload_stats(payload_path: Path) -> Dict[str, object]:
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    docs = sorted(
        payload.get("documents", []),
        key=lambda d: (str(d.get("document_id", "")), str(d.get("filename", ""))),
    )
    vocab_map: Dict[int, str] = {}
    non_empty_ws = total_positions = dedup_pairs = 0
    for d in docs:
        ids = [int(x) for x in d.get("token_id_list", []) if int(x) > 0]
        if ids:
            non_empty_ws += 1
        total_positions += len(ids)
        dedup_pairs += len(set(ids))
        for item in d.get("tfidf", []):
            vocab_map[int(item["token_id"])] = str(item["token"])
    return {
        "doc_count": len(docs),
        "non_empty_weighted_sequences": non_empty_ws,
        "total_token_positions": total_positions,
        "dedup_pairs": dedup_pairs,
        "active_vocab_size": len(vocab_map),
        "documents_canonical_sha256": hashlib.sha256(
            json.dumps(docs, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "vocab_mapping_sha256": hashlib.sha256(
            json.dumps(sorted(vocab_map.items()), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }


def run_worker(corpus_dir: Path, out_dir: Path, min_ws: float) -> None:
    from sequencer.core.application import _load_documents, _persist_outputs
    from sequencer.pipeline.pipeline import PipelineConfig, SequencingPipeline

    documents, document_names, document_filenames = _load_documents(corpus_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig(
        lowercase=True,
        remove_html=True,
        remove_urls=True,
        remove_emails=True,
        remove_punctuation=True,
        remove_stop_words=True,
        stopword_language="en",
        stopword_source="custom",
        use_lemmatization=True,
        min_token_length=1,
        min_frequency=1,
        binary_bow=False,
        sublinear_tf=False,
        emit_tfidf_original=True,
        lemmatizer_type="lemminflect-ptb",
        spacy_model="en_core_web_sm",
        enable_spellcheck=False,
    )
    pipeline = SequencingPipeline(cfg)
    pipeline._worker_count = 1
    pipeline._ensure_lemmatizer_initialized()

    t0 = time.perf_counter()
    result = pipeline.execute(documents, document_names=document_names, document_filenames=document_filenames)
    exec_sec = time.perf_counter() - t0
    _persist_outputs(out_dir, documents, result)

    payload_path = out_dir / "documents_payload.json"
    db_path = out_dir / "db_fullpos.txt"
    w_path = out_dir / "w_L2_txt_mean.txt"
    unw_path = out_dir / "w_unweighted.txt"
    pat_path = out_dir / f"patterns_{min_ws}.txt"
    id_to_tok, exp_stats = export_spmf_dedup_and_weights(payload_path, db_path, w_path, unw_path)

    java_exe, javac_exe = find_java_tools()
    java_info, pat_info = {}, {}
    if java_exe and javac_exe:
        ensure_compiled(javac_exe)
        java_info = run_java_wprefixspan(java_exe, db_path, w_path, pat_path, min_ws=min_ws, threads=1)
        pat_info = parse_pattern_file(pat_path, id_to_tok)
        pat_info.pop("patterns_map", None)
        pat_info["top_len2"] = compute_seq_supports(db_path, pat_info["top_len2"][:10])
        pat_info["top_len2_nonrep"] = compute_seq_supports(db_path, pat_info["top_len2_nonrep"][:10])

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    check_files = [
        "token_id_sequences.txt",
        "tfidf_vectors.txt",
        "bow_vectors.txt",
        "token_sequences.txt",
        "token_sequences.csv",
        "token_sequences.json",
        "tfidf_tokens_full.txt",
        "db_fullpos.txt",
        "w_L2_txt_mean.txt",
    ]
    if pat_path.exists():
        check_files.append(pat_path.name)

    meta = {
        "exec_seconds": exec_sec,
        "corpus": manifest["corpus"],
        "timings": manifest["timings"],
        "export_stats": exp_stats,
        "canonical_stats": canonical_payload_stats(payload_path),
        "file_sha256": {fn: sha256_file(out_dir / fn) for fn in check_files},
        "java_info": java_info,
        "pattern_summary": pat_info,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="3-run SHA-256 & W-PrefixSpan verification for Reuter_50_50.")
    parser.add_argument("--verify-archived", action="store_true", help="Verify archived 5,000-doc evidence (Tables 7-10).")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Directory with 5,000 extracted .txt files.")
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional UCI reuter_50_50.zip to extract.")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "tmp" / "repro_3runs")
    parser.add_argument("--min-ws", type=float, default=0.05)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--worker-run", type=int, default=None)
    args = parser.parse_args()

    if args.verify_archived or (args.corpus_dir is None and args.zip_path is None and args.worker_run is None):
        print(json.dumps(verify_archived_reuter5k(ARCHIVED_R5K), indent=2))
        return 0

    corpus_dir = args.corpus_dir
    if corpus_dir is None and args.zip_path is not None:
        corpus_dir = prepare_reuter_zip(args.zip_path, args.out_root / "corpus")
    assert corpus_dir is not None and corpus_dir.exists()

    if args.worker_run is not None:
        run_worker(corpus_dir, args.out_root / f"run_{args.worker_run}", args.min_ws)
        return 0

    args.out_root.mkdir(parents=True, exist_ok=True)
    for r in range(1, args.runs + 1):
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--corpus-dir",
                str(corpus_dir),
                "--out-root",
                str(args.out_root),
                "--min-ws",
                str(args.min_ws),
                "--worker-run",
                str(r),
            ],
            check=True,
        )

    metas = [json.loads((args.out_root / f"run_{r}" / "run_meta.json").read_text(encoding="utf-8")) for r in range(1, args.runs + 1)]
    det = {
        k: len({m["file_sha256"][k] for m in metas}) == 1
        for k in metas[0]["file_sha256"]
    }
    det["documents_canonical_sha256"] = len({m["canonical_stats"]["documents_canonical_sha256"] for m in metas}) == 1
    det["vocab_mapping_sha256"] = len({m["canonical_stats"]["vocab_mapping_sha256"] for m in metas}) == 1
    summary = {"runs": metas, "determinism_all_runs": all(det.values()), "determinism_details": det}
    (args.out_root / "summary_determinism.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"determinism_all_runs": summary["determinism_all_runs"], "determinism_details": det}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
