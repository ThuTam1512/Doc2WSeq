"""Portable 100-run zero-leakage lemmatisation benchmark (UD GENTLE/EWT/PUD + AGID; Table 6, Tables A1-A2, Figure 3)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, List, Set, Tuple
import urllib.request
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARCHIVED_100X_JSON = (
    REPO_ROOT
    / "data"
    / "Output"
    / "Paper_Evidence"
    / "02_Lemmatisation_Table6_Figure3_100x"
    / "results_100x_comparison.json"
)
DEFAULT_UD_DIR = REPO_ROOT / "tmp" / "ud_datasets"
UD_URLS = {
    "gentle": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-GENTLE/master/en_gentle-ud-test.conllu",
    "ewt": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-test.conllu",
    "pud": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-PUD/master/en_pud-ud-test.conllu",
}
CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV"}
UPOS_MAP = {"V": ["VERB"], "A": ["ADJ", "ADV"], "N": ["NOUN"]}
PTB_MAP = {
    "V": ["VB", "VBD", "VBG", "VBN", "VBP", "VBZ"],
    "A": ["JJ", "JJR", "JJS", "RB", "RBR", "RBS"],
    "N": ["NN", "NNS", "NNP", "NNPS"],
}
ALL_DATASETS = ["gentle", "ewt", "pud", "agid"]
UD_MODELS = [
    ("lemminflect_ptb", "LemmInflect-PTB (LemmInflect 0.2.3 + spaCy 3.8.18)"),
    ("lemminflect_ptb_nodet", "LemmInflect-PTB (ablation: no det norm)"),
    ("spacy_sm", "spaCy 3.8.18 (en_core_web_sm 3.8.0)"),
    ("nltk_wn", "NLTK 3.10.4 (PerceptronTagger Eng + WordNet)"),
    ("stanza_corenlp", "Stanza 1.15.1 + CoreNLP 4.6.0"),
]
AGID_MODELS = [
    ("lemminflect_ptb", "LemmInflect-PTB (LemmInflect 0.2.3 + WordNet OOV)"),
    ("lemminflect_ptb_li_only", "LemmInflect-PTB (ablation: LI-only OOV)"),
    ("lemminflect", "LemmInflect 0.2.3 (standalone)"),
    ("spacy_sm", "spaCy 3.8.18 (en_core_web_sm 3.8.0)"),
    ("nltk_wn", "NLTK 3.10.4 (WordNet)"),
    ("stanza_corenlp", "Stanza 1.15.1 + CoreNLP 4.6.0"),
]


def parse_conllu(path: Path) -> Tuple[List[List[str]], List[List[str]], List[List[str]]]:
    """Parses a Universal Dependencies CoNLL-U test split into word, UPOS, and gold-lemma lists."""
    sentences_words, sentences_upos, sentences_lemmas = [], [], []
    words, upos, lemmas = [], [], []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line:
                if words:
                    sentences_words.append(words)
                    sentences_upos.append(upos)
                    sentences_lemmas.append(lemmas)
                    words, upos, lemmas = [], [], []
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            words.append(cols[1])
            lemmas.append(cols[2])
            upos.append(cols[3])
    if words:
        sentences_words.append(words)
        sentences_upos.append(upos)
        sentences_lemmas.append(lemmas)
    return sentences_words, sentences_upos, sentences_lemmas


def compute_ud_accuracy(
    preds: List[List[str]],
    golds: List[List[str]],
    upos_lists: List[List[str]],
) -> Dict[str, object]:
    total = correct_ci = correct_cs = total_nopunct = correct_nopunct_ci = total_content = correct_content_ci = 0
    for pred_s, gold_s, upos_s in zip(preds, golds, upos_lists):
        if len(pred_s) != len(gold_s):
            raise ValueError(f"Token count mismatch: {len(pred_s)} vs {len(gold_s)}")
        for p, g, u in zip(pred_s, gold_s, upos_s):
            total += 1
            if p == g:
                correct_cs += 1
            if p.lower() == g.lower():
                correct_ci += 1
            if u != "PUNCT":
                total_nopunct += 1
                if p.lower() == g.lower():
                    correct_nopunct_ci += 1
            if u in CONTENT_UPOS:
                total_content += 1
                if p.lower() == g.lower():
                    correct_content_ci += 1
    return {
        "total_tokens": total,
        "total_tokens_no_punct": total_nopunct,
        "total_content_tokens": total_content,
        "accuracy_ci_pct": (correct_ci / total * 100.0) if total else 0.0,
        "accuracy_cs_pct": (correct_cs / total * 100.0) if total else 0.0,
        "accuracy_no_punct_ci_pct": (correct_nopunct_ci / total_nopunct * 100.0) if total_nopunct else 0.0,
        "accuracy_content_ci_pct": (correct_content_ci / total_content * 100.0) if total_content else 0.0,
    }


def load_agid_entries(infl_csv: Path) -> List[Tuple[str, str, str]]:
    infl_dict: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    with infl_csv.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            lemma, pos_type = parts[0], parts[1]
            for infl in parts[2:]:
                if infl == "<>":
                    continue
                for sp in infl.split("/"):
                    if sp != "a":
                        infl_dict[(sp, pos_type)].append(lemma)
    return [(infl, pos_type, lemmas[0]) for (infl, pos_type), lemmas in infl_dict.items() if len(lemmas) == 1]


def score_agid(entries: List[Tuple[str, str, str]], preds: List[Set[str]]) -> Dict[str, object]:
    counts = {"V": 0, "N": 0, "A": 0}
    errors = {"V": 0, "N": 0, "A": 0}
    no_ret = 0
    for (_, pos_type, gold), plemmas in zip(entries, preds):
        counts[pos_type] += 1
        if not plemmas:
            no_ret += 1
            errors[pos_type] += 1
        elif gold not in plemmas:
            errors[pos_type] += 1
    total = len(entries)
    total_err = sum(errors.values())
    return {
        "total": total,
        "errors": total_err,
        "no_returns": no_ret,
        "overall_pct": 100.0 * (1.0 - total_err / total),
        "verb_pct": 100.0 * (1.0 - errors["V"] / counts["V"]),
        "noun_pct": 100.0 * (1.0 - errors["N"] / counts["N"]),
        "adj_adv_pct": 100.0 * (1.0 - errors["A"] / counts["A"]),
        "counts": counts,
        "errors_by_pos": errors,
    }


def _tree_procs(root_proc):
    procs = [root_proc]
    try:
        procs.extend(root_proc.children(recursive=True))
    except Exception:
        pass
    return procs


def _tree_rss_bytes(root_proc) -> int:
    total = 0
    for p in _tree_procs(root_proc):
        try:
            total += p.memory_info().rss
        except Exception:
            pass
    return total


def _tree_cpu_map(root_proc) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for p in _tree_procs(root_proc):
        try:
            ct = p.cpu_times()
            out[p.pid] = float(ct.user + ct.system)
        except Exception:
            pass
    return out


def _preds_digest(preds) -> str:
    h = hashlib.sha256()
    for item in preds:
        if isinstance(item, set):
            h.update(("|".join(sorted(item)) + "\n").encode("utf-8"))
        elif isinstance(item, list):
            h.update((" ".join(item) + "\n").encode("utf-8"))
        else:
            h.update((str(item) + "\n").encode("utf-8"))
    return h.hexdigest()


def _measure_runs(reset_fn: Callable[[], None], run_once: Callable[[], object], runs: int):
    import psutil

    proc = psutil.Process(os.getpid())
    peak_rss_bytes = 0
    sampling_active = threading.Event()
    stop_sampler = threading.Event()

    def sampler() -> None:
        nonlocal peak_rss_bytes
        while not stop_sampler.is_set():
            if sampling_active.is_set():
                peak_rss_bytes = max(peak_rss_bytes, _tree_rss_bytes(proc))
            stop_sampler.wait(0.01)

    t_sample = threading.Thread(target=sampler, daemon=True)
    t_sample.start()
    run_times, wall_total, cpu_delta_total = [], 0.0, 0.0
    first_digest, last_preds = "", None
    try:
        for i in range(1, runs + 1):
            reset_fn()
            peak_rss_bytes = max(peak_rss_bytes, _tree_rss_bytes(proc))
            sampling_active.set()
            c_before = _tree_cpu_map(proc)
            t0 = time.perf_counter()
            preds = run_once()
            dt = time.perf_counter() - t0
            c_after = _tree_cpu_map(proc)
            sampling_active.clear()
            peak_rss_bytes = max(peak_rss_bytes, _tree_rss_bytes(proc))
            run_times.append(dt)
            wall_total += dt
            cpu_delta_total += sum(max(0.0, c_after[pid] - c_before.get(pid, 0.0)) for pid in c_after)
            if i == 1:
                first_digest = _preds_digest(preds)
            if i == runs:
                last_preds = preds
    finally:
        stop_sampler.set()
        t_sample.join(timeout=1.0)

    deterministic = first_digest == _preds_digest(last_preds)
    avg_cpu_pct = (cpu_delta_total / wall_total * 100.0) if wall_total > 0 else 0.0
    return last_preds, run_times, avg_cpu_pct, peak_rss_bytes / (1024.0 * 1024.0), deterministic


def _summarize(
    *,
    dataset: str,
    model_key: str,
    version: str,
    num_items: int,
    num_lines: int | None,
    runs: int,
    batch_size: int | None,
    run_times: List[float],
    avg_cpu_pct: float,
    peak_rss_mb: float,
    accuracy: Dict[str, object],
    deterministic: bool,
) -> Dict[str, object]:
    sorted_t = sorted(run_times)
    mean_s = statistics.mean(run_times)
    std_s = statistics.stdev(run_times) if len(run_times) > 1 else 0.0
    ci95_s = (1.96 * std_s / math.sqrt(len(run_times))) if len(run_times) > 1 else 0.0
    iqr_s = (
        statistics.quantiles(sorted_t, n=4, method="inclusive")[2]
        - statistics.quantiles(sorted_t, n=4, method="inclusive")[0]
        if len(sorted_t) >= 4
        else (sorted_t[-1] - sorted_t[0])
    )
    out: Dict[str, object] = {
        "dataset": dataset,
        "model_key": model_key,
        "version": version,
        "num_items": num_items,
        "runs": runs,
        "mean_seconds": mean_s,
        "std_seconds": std_s,
        "ci95_seconds": ci95_s,
        "median_seconds": statistics.median(run_times),
        "iqr_seconds": iqr_s,
        "min_seconds": min(run_times),
        "max_seconds": max(run_times),
        "cv_pct": (std_s / mean_s * 100.0) if mean_s > 0 else 0.0,
        "tokens_per_second": (num_items / mean_s) if mean_s > 0 else 0.0,
        "avg_cpu_pct_1core": avg_cpu_pct,
        "peak_rss_mb": peak_rss_mb,
        "deterministic_all_runs": deterministic,
        "accuracy": accuracy,
        "run_times": run_times,
    }
    if num_lines is not None:
        out["num_lines"] = num_lines
    if batch_size is not None:
        out["batch_size"] = batch_size
    return out


def ensure_ud_file(dataset_key: str, ud_dir: Path) -> Path:
    ud_dir.mkdir(parents=True, exist_ok=True)
    target = ud_dir / Path(UD_URLS[dataset_key]).name
    if not target.exists():
        urllib.request.urlretrieve(UD_URLS[dataset_key], target)
    return target


def worker_ud(
    dataset_key: str,
    model_key: str,
    runs: int,
    batch_size: int,
    ud_dir: Path,
    corenlp_home: Path | None,
) -> Dict[str, object]:
    import psutil

    conllu_path = ensure_ud_file(dataset_key, ud_dir)
    sentences, upos_lists, gold_lemmas = parse_conllu(conllu_path)
    num_lines, num_tokens = len(sentences), sum(len(s) for s in sentences)
    warmup_sent = [["Researchers", "evaluated", "systems", "."]]
    cleanup_fn = None

    if model_key in {"lemminflect_ptb", "lemminflect_ptb_nodet"}:
        import lemminflect
        import spacy
        from sequencer.lemmatizers.lemmatizer_lemmaInflect import LemmInflectPTB, _lemma_cached

        norm_det = model_key == "lemminflect_ptb"
        lem = LemmInflectPTB(
            "en_core_web_sm",
            preserve_token_alignment=True,
            normalize_ud_determiners=norm_det,
            handle_title_nnps=True,
            verify_oov=True,
            use_wordnet_oov_lexicon=True,
            batch_size=batch_size,
        )
        _ = lem.lemmatize_documents(warmup_sent)
        version = f"LemmInflect-PTB ({lemminflect.__version__} + spaCy {spacy.__version__})"

        def reset_fn() -> None:
            lem._nlp = None
            gc.collect()
            lem._nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "attribute_ruler", "lemmatizer"])
            lem._core.lemmatize_lower_cached.cache_clear()
            _lemma_cached.cache_clear()
            _ = lem.lemmatize_documents(warmup_sent)
            lem._core.lemmatize_lower_cached.cache_clear()

        def run_once() -> List[List[str]]:
            return lem.lemmatize_documents(sentences)

    elif model_key == "spacy_sm":
        import spacy
        from spacy.tokens import Doc

        state = {"nlp": spacy.load("en_core_web_sm", disable=["ner", "parser"])}
        version = f"spaCy {spacy.__version__} (en_core_web_sm)"

        def reset_fn() -> None:
            state["nlp"] = None
            gc.collect()
            nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            dw = Doc(nlp.vocab, words=warmup_sent[0])
            for _, comp in nlp.pipeline:
                dw = comp(dw)
            state["nlp"] = nlp

        def run_once() -> List[List[str]]:
            nlp = state["nlp"]
            docs = [Doc(nlp.vocab, words=s) for s in sentences]
            for _, component in nlp.pipeline:
                docs = list(component.pipe(docs, batch_size=batch_size))
            return [[t.lemma_ if t.lemma_ else t.text for t in doc] for doc in docs]

    elif model_key == "nltk_wn":
        import nltk

        version = f"NLTK {nltk.__version__} (PerceptronTagger + WordNet)"
        state = {"wnl": nltk.stem.WordNetLemmatizer()}

        def penn_to_wn(tag: str) -> str | None:
            return {"J": "a", "V": "v", "N": "n", "R": "r"}.get(tag[:1])

        def reset_fn() -> None:
            state["wnl"] = nltk.stem.WordNetLemmatizer()
            _ = nltk.pos_tag(warmup_sent[0])
            _ = state["wnl"].lemmatize("testing", "v")

        def run_once() -> List[List[str]]:
            wnl = state["wnl"]
            out: List[List[str]] = []
            for sent_tagged in nltk.pos_tag_sents(sentences):
                out.append([wnl.lemmatize(w, penn_to_wn(p)) if penn_to_wn(p) else w for w, p in sent_tagged])
            return out

    elif model_key == "stanza_corenlp":
        import stanza
        from stanza.server import CoreNLPClient

        if not corenlp_home or not corenlp_home.exists():
            raise FileNotFoundError("--corenlp-home is required for stanza_corenlp")
        cp = str(corenlp_home / "*")
        os.environ["CORENLP_HOME"] = str(corenlp_home)
        os.environ["CLASSPATH"] = cp
        version = f"Stanza {stanza.__version__} + CoreNLP"
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        client = CoreNLPClient(
            annotators=["tokenize", "ssplit", "pos", "lemma"],
            properties={"tokenize.whitespace": True, "ssplit.eolonly": True},
            endpoint=f"http://localhost:{port}",
            memory="4G",
            be_quiet=True,
            classpath=cp,
            timeout=120000,
        )
        client.ensure_alive()
        cleanup_fn = client.stop
        for _ in range(5):
            _ = client.annotate(" ".join(warmup_sent[0]))
        batched_inputs = ["\n".join(" ".join(s) for s in sentences[i : i + batch_size]) for i in range(0, len(sentences), batch_size)]

        def reset_fn() -> None:
            pass

        def run_once() -> List[List[str]]:
            out: List[List[str]] = []
            for chunk in batched_inputs:
                ann = client.annotate(chunk)
                for sent in ann.sentence:
                    out.append([tok.lemma if tok.lemma else tok.word for tok in sent.token])
            return out
    else:
        raise ValueError(f"Unsupported UD model: {model_key}")

    proc = psutil.Process(os.getpid())
    try:
        preds, run_times, avg_cpu_pct, peak_rss_mb, det = _measure_runs(reset_fn, run_once, runs)
    finally:
        if cleanup_fn:
            try:
                cleanup_fn()
            except Exception:
                pass
            for ch in proc.children(recursive=True):
                try:
                    ch.kill()
                except Exception:
                    pass

    return _summarize(
        dataset=dataset_key,
        model_key=model_key,
        version=version,
        num_items=num_tokens,
        num_lines=num_lines,
        runs=runs,
        batch_size=batch_size,
        run_times=run_times,
        avg_cpu_pct=avg_cpu_pct,
        peak_rss_mb=peak_rss_mb,
        accuracy=compute_ud_accuracy(preds, gold_lemmas, upos_lists),
        deterministic=det,
    )


def summarize_archived(json_path: Path = ARCHIVED_100X_JSON) -> None:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"Runs per config: {payload['runs']} | Batch size: {payload['batch_size']}")
    for ds, rows in payload["datasets"].items():
        print(f"\n--- {ds.upper()} ---")
        for r in rows:
            acc = r["accuracy"]
            if ds == "agid":
                print(
                    f"  {r['model_key']:20s} | overall={acc['overall_pct']:.2f}% | "
                    f"V={acc['verb_pct']:.2f}% | N={acc['noun_pct']:.2f}% | A={acc['adj_adv_pct']:.2f}% | "
                    f"mean={r['mean_seconds']:.4f}s | det={r['deterministic_all_runs']}"
                )
            else:
                print(
                    f"  {r['model_key']:20s} | all={acc['accuracy_ci_pct']:.2f}% | "
                    f"content={acc['accuracy_content_ci_pct']:.2f}% | "
                    f"tok/s={r['tokens_per_second']:8.2f} | mean={r['mean_seconds']:.4f}s+-{r['std_seconds']:.4f} | "
                    f"cpu={r['avg_cpu_pct_1core']:.2f}% | ram={r['peak_rss_mb']:.2f} MiB | "
                    f"det={r['deterministic_all_runs']}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable 100-run UD & AGID lemmatisation benchmark.")
    parser.add_argument("--verify-archived", action="store_true", help="Print Table 6 & Tables A1-A2 from archived JSON.")
    parser.add_argument("--datasets", nargs="+", default=["gentle", "ewt", "pud"], choices=["gentle", "ewt", "pud"])
    parser.add_argument("--models", nargs="+", default=["lemminflect_ptb", "spacy_sm", "nltk_wn"])
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ud-dir", type=Path, default=DEFAULT_UD_DIR)
    parser.add_argument("--corenlp-home", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "tmp" / "results_100x.json")
    parser.add_argument("--worker", nargs=2, default=None, metavar=("DATASET", "MODEL"))
    args = parser.parse_args()

    if args.verify_archived:
        summarize_archived()
        return 0

    if args.worker:
        ds_key, m_key = args.worker
        res = worker_ud(ds_key, m_key, args.runs, args.batch_size, args.ud_dir, args.corenlp_home)
        print(json.dumps(res, indent=2))
        return 0

    results_by_ds: Dict[str, List[dict]] = {}
    for ds in args.datasets:
        for mk, ml in UD_MODELS:
            if mk not in args.models:
                continue
            cmd = [
                sys.executable,
                "-s",
                str(Path(__file__).resolve()),
                "--worker",
                ds,
                mk,
                "--runs",
                str(args.runs),
                "--batch-size",
                str(args.batch_size),
                "--ud-dir",
                str(args.ud_dir),
            ]
            if args.corenlp_home:
                cmd.extend(["--corenlp-home", str(args.corenlp_home)])
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tempfile.gettempdir(), check=True)
            row = json.loads(proc.stdout)
            row["label"] = ml
            results_by_ds.setdefault(ds, []).append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": args.runs, "batch_size": args.batch_size, "datasets": results_by_ds}, indent=2), encoding="utf-8")
    print(f"Saved results -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
