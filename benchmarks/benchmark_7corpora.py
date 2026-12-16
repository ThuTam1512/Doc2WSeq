"""Portable 7-corpus cross-system throughput, Jaccard overlap, and vocabulary reduction benchmark."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARCHIVED_7CORP_JSON = (
    REPO_ROOT
    / "data"
    / "Output"
    / "Paper_Evidence"
    / "03_Seven_Corpora_Benchmark"
    / "doc2wseq_7corpora_ptb_results.json"
)
DEFAULT_DATASETS_DIR = REPO_ROOT / "tmp" / "datasets"
DATASET_NAMES = [
    "ag_news",
    "reuters_21578",
    "20_newsgroups",
    "cranfield",
    "nfcorpus",
    "scifact",
    "pubmed_200k_rct",
]


def load_preprocessed_corpus(dataset_path: Path) -> Tuple[List[List[str]], set[str], int]:
    """Runs Doc2WSeq Step 1 & Step 2 deterministically so every backend sees identical input."""
    from sequencer.preprocessing.text_preprocessor import TextPreprocessor, TextPreprocessorConfig
    from sequencer.preprocessing.tokenizer import Tokenizer
    from sequencer.stopwords.stop_word_filter import StopWordFilter

    raw_docs: List[str] = json.loads(dataset_path.read_text(encoding="utf-8"))
    pre = TextPreprocessor(TextPreprocessorConfig(lowercase=False))
    tok = Tokenizer(min_token_length=1)
    sw = StopWordFilter(language="en", source="custom", assume_lowercase=True)

    cleaned = pre.preprocess_all(raw_docs)
    tokenized = [[t for t in ts if t and t.strip()] for ts in tok.tokenize_all(cleaned)]
    protected = pre.protected_words
    baseline_filtered = sw.filter_all([[t.lower() for t in ts] for ts in tokenized])
    raw_vocab = len({t for ts in baseline_filtered for t in ts})
    return tokenized, protected, raw_vocab


def filter_post_lemma(lemmatized_docs: List[List[str]]) -> Tuple[List[List[str]], int, int]:
    """Applies Doc2WSeq case-folding & custom stop-word filtering."""
    from sequencer.stopwords.stop_word_filter import StopWordFilter

    sw = StopWordFilter(language="en", source="custom", assume_lowercase=True)
    lowered = [[t.lower() for t in ts if t and t.strip()] for ts in lemmatized_docs]
    filtered = sw.filter_all(lowered)
    filtered = [[t for t in ts if t and t.strip()] for ts in filtered]
    vocab_size = len({t for ts in filtered for t in ts})
    retained_tokens = sum(len(ts) for ts in filtered)
    return filtered, vocab_size, retained_tokens


def run_worker(dataset_path: Path, model_key: str, runs: int, batch_size: int, stanza_dir: Path) -> Dict[str, object]:
    import psutil

    tokenized_docs, protected_words, raw_vocab = load_preprocessed_corpus(dataset_path)
    num_docs = len(tokenized_docs)
    num_input_tokens = sum(len(ts) for ts in tokenized_docs)
    warmup_docs = tokenized_docs[: min(10, num_docs)]
    proc = psutil.Process(os.getpid())

    if model_key == "lemminflect_ptb":
        from sequencer.lemmatizers.lemmatizer_lemmaInflect import LemmInflectPTB

        lemmatizer = LemmInflectPTB(
            "en_core_web_sm",
            preserve_token_alignment=False,
            normalize_ud_determiners=True,
            handle_title_nnps=True,
            verify_oov=True,
            use_wordnet_oov_lexicon=True,
            batch_size=batch_size,
        )
        lemmatizer.set_known_words(protected_words)

        def run_once(docs_in: List[List[str]]) -> List[List[str]]:
            lemmatizer._core.lemmatize_lower_cached.cache_clear()
            return lemmatizer.lemmatize_documents(docs_in)

    elif model_key in {"spacy_sm", "spacy_trf"}:
        import spacy
        from spacy.tokens import Doc

        spacy_name = "en_core_web_trf" if model_key == "spacy_trf" else "en_core_web_sm"
        nlp = spacy.load(spacy_name, disable=["ner"])

        def run_once(docs_in: List[List[str]]) -> List[List[str]]:
            spacy_docs = [Doc(nlp.vocab, words=ts) for ts in docs_in]
            for _, component in nlp.pipeline:
                spacy_docs = list(component.pipe(spacy_docs, batch_size=batch_size))
            return [[t.lemma_ if t.lemma_ else t.text for t in doc] for doc in spacy_docs]

    elif model_key == "stanza_en":
        import stanza

        nlp = stanza.Pipeline(
            "en",
            dir=str(stanza_dir),
            processors="tokenize,pos,lemma",
            tokenize_pretokenized=True,
            download_method=stanza.DownloadMethod.REUSE_RESOURCES,
            use_gpu=False,
            verbose=False,
        )

        def run_once(docs_in: List[List[str]]) -> List[List[str]]:
            doc = nlp(docs_in)
            out: List[List[str]] = []
            for sent in doc.sentences:
                if len(sent.words) == len(sent.tokens):
                    out.append([w.lemma if w.lemma is not None else w.text for w in sent.words])
                else:
                    out.append(
                        [tok.words[0].lemma if tok.words and tok.words[0].lemma is not None else tok.text for tok in sent.tokens]
                    )
            return out
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    _ = run_once(warmup_docs)

    peak_rss_bytes = proc.memory_info().rss
    stop_event = threading.Event()

    def sampler() -> None:
        nonlocal peak_rss_bytes
        while not stop_event.is_set():
            try:
                rss = proc.memory_info().rss
                if rss > peak_rss_bytes:
                    peak_rss_bytes = rss
            except Exception:
                pass
            stop_event.wait(0.01)

    sampler_thread = threading.Thread(target=sampler, daemon=True)
    sampler_thread.start()

    run_times: List[float] = []
    last_lemmatized: List[List[str]] = []
    cpu_start = proc.cpu_times()
    wall_start = time.perf_counter()
    for _ in range(runs):
        t0 = time.perf_counter()
        last_lemmatized = run_once(tokenized_docs)
        run_times.append(time.perf_counter() - t0)
    wall_end = time.perf_counter()
    cpu_end = proc.cpu_times()
    stop_event.set()
    sampler_thread.join(timeout=1.0)

    mem_info = proc.memory_info()
    peak_rss_bytes = max(peak_rss_bytes, mem_info.rss)
    total_wall = wall_end - wall_start
    total_cpu = (cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)
    mean_sec = statistics.mean(run_times)
    std_sec = statistics.stdev(run_times) if len(run_times) > 1 else 0.0
    filtered_docs, vocab_size, retained_tokens = filter_post_lemma(last_lemmatized)

    return {
        "dataset": dataset_path.stem,
        "model_key": model_key,
        "num_docs": num_docs,
        "num_input_tokens": num_input_tokens,
        "runs": runs,
        "batch_size": batch_size,
        "mean_seconds": mean_sec,
        "std_seconds": std_sec,
        "ms_per_doc": (mean_sec * 1000.0) / num_docs if num_docs else 0.0,
        "tokens_per_second": num_input_tokens / mean_sec if mean_sec > 0 else 0.0,
        "avg_cpu_pct_1core": (total_cpu / total_wall * 100.0) if total_wall > 0 else 0.0,
        "peak_rss_mb": peak_rss_bytes / (1024 * 1024),
        "raw_vocab_no_lemma": raw_vocab,
        "vocab_after_lemma": vocab_size,
        "vocab_reduction_pct": ((raw_vocab - vocab_size) / raw_vocab * 100.0) if raw_vocab else 0.0,
        "retained_tokens_after_stopword": retained_tokens,
        "run_times": run_times,
        "vocab_list": sorted({t for ts in filtered_docs for t in ts}),
    }


def summarize_archived(json_path: Path = ARCHIVED_7CORP_JSON) -> None:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    by_ds: Dict[str, Dict[str, dict]] = {}
    for row in rows:
        by_ds.setdefault(row["dataset"], {})[row["model_key"]] = row
    for ds in DATASET_NAMES:
        m = by_ds[ds]
        s1, trf, stz = m["lemminflect_ptb"], m["spacy_trf"], m["stanza_en"]
        print(
            f"{ds:15s} | docs={s1['num_docs']:3d} | tok={s1['num_input_tokens']:5d} | "
            f"S1={s1['tokens_per_second']:8.1f} tok/s | vs_trf={trf['mean_seconds']/s1['mean_seconds']:4.1f}x | "
            f"vs_stz={stz['mean_seconds']/s1['mean_seconds']:4.1f}x | "
            f"j_trf={s1['jaccard_vs_trf']:.2f}% | j_stz={s1['jaccard_vs_stanza']:.2f}% | "
            f"vred={s1['vocab_reduction_pct']:.2f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable 7-corpus benchmark (Section 3.5.1).")
    parser.add_argument("--verify-archived", action="store_true", help="Print Section 3.5.1 summary from archived JSON.")
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS_DIR)
    parser.add_argument("--stanza-dir", type=Path, default=REPO_ROOT / "tmp" / "stanza_resources")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "tmp" / "doc2wseq_7corpora_results.json")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    if args.verify_archived:
        summarize_archived()
        return 0

    if args.worker and args.dataset:
        with contextlib.redirect_stdout(sys.stderr):
            res = run_worker(args.dataset, args.worker, args.runs, args.batch_size, args.stanza_dir)
        sys.stdout.write(json.dumps(res))
        return 0

    dataset_files = [args.dataset] if args.dataset else [args.datasets_dir / f"{n}.json" for n in DATASET_NAMES]
    models = [
        ("lemminflect_ptb", "LemmInflect-PTB (lemminflect + spaCy POS [en_core_web_sm])"),
        ("spacy_sm", "spaCy built-in (en_core_web_sm)"),
        ("spacy_trf", "spaCy transformer (en_core_web_trf)"),
        ("stanza_en", "Stanza neural (en)"),
    ]
    all_results: List[Dict[str, object]] = []
    for ds_path in dataset_files:
        ds_results: Dict[str, Dict[str, object]] = {}
        for key, label in models:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--dataset",
                str(ds_path),
                "--worker",
                key,
                "--runs",
                str(args.runs),
                "--batch-size",
                str(args.batch_size),
                "--stanza-dir",
                str(args.stanza_dir),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            payload = json.loads(proc.stdout)
            payload["label"] = label
            ds_results[key] = payload
        trf_vocab = set(ds_results["spacy_trf"]["vocab_list"])
        stanza_vocab = set(ds_results["stanza_en"]["vocab_list"])
        for payload in ds_results.values():
            v = set(payload.pop("vocab_list"))
            payload["jaccard_vs_trf"] = len(v & trf_vocab) / len(v | trf_vocab) * 100.0 if (v | trf_vocab) else 100.0
            payload["jaccard_vs_stanza"] = len(v & stanza_vocab) / len(v | stanza_vocab) * 100.0 if (v | stanza_vocab) else 100.0
            all_results.append(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
