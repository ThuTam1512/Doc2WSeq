from __future__ import annotations

import warnings
warnings.simplefilter("ignore", DeprecationWarning)

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from ..io.document_reader import DocumentReader
from ..io.sequence_writer import OutputFormat, SequenceWriter
from ..vectorization.tf_formula import TFFormula
from ..vectorization.idf_formula import IDFFormula
from ..pipeline.pipeline import PipelineConfig, PipelineResult, SequencingPipeline
from ..utils.performance_monitor import PerformanceMonitor


def _resolve_project_root() -> Path:
    """Infers the project root directory by walking up from the current file's location until finding a directory containing 'data' or 'Data' subfolders, falling back to a conservative ancestor if not found."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "data").exists() or (parent / "Data").exists():
            return parent
    return current.parents[3]


PROJECT_ROOT = _resolve_project_root()
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "Input"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "Output"


def run_pipeline_from_paths(
    input_path: Path,
    output_dir: Path,
    config: PipelineConfig | None = None,
    *,
    return_result: bool = False,
) -> Dict[str, str] | Tuple[Dict[str, str], PipelineResult]:
    """Executes the complete document-to-sequence pipeline from input paths, processes documents through preprocessing, tokenization, vectorization, and persists all outputs to the specified directory, optionally returning the pipeline result."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    documents, document_names, document_filenames = _load_documents(input_path)
    if not documents:
        raise ValueError(f"No documents found to process in: {input_path}")

    pipeline = SequencingPipeline(config)
    monitor = PerformanceMonitor()

    monitor.start_processing()
    monitor.start_operation("pipeline")
    result = pipeline.execute(documents, document_names=document_names, document_filenames=document_filenames)
    monitor.end_operation("pipeline")

    monitor.start_operation("write_outputs")
    outputs, write_timings = _persist_outputs(output_dir, documents, result)
    monitor.end_operation("write_outputs")

    monitor.end_processing()

    result.write_timings = write_timings
    result.print_summary()

    if return_result:
        return outputs, result
    return outputs


def _load_documents(input_path: Path) -> Tuple[List[str], List[str], List[str]]:
    """Loads documents from a file or directory, generating stable labels and filenames, handling both single files and directories with subfolders or flat structures."""
    if input_path.is_file():
        reader = DocumentReader(input_path)
        documents = reader.read_documents()
        names = [input_path.name if len(documents) == 1 else f"{input_path.name}#{idx + 1}" for idx in range(len(documents))]
        filenames = [input_path.stem if len(documents) == 1 else f"{input_path.stem}#{idx + 1}" for idx in range(len(documents))]
        return documents, names, filenames

    documents: List[str] = []
    names: List[str] = []
    filenames: List[str] = []

    subfolders = [d for d in input_path.iterdir() if d.is_dir()]
    if subfolders:
        for subfolder in sorted(subfolders):
            label = subfolder.name
            for file_path in _supported_input_files(subfolder):
                if not file_path.is_file():
                    continue
                reader = DocumentReader(file_path)
                file_documents = reader.read_documents()
                for idx, document in enumerate(file_documents):
                    suffix = "" if len(file_documents) == 1 else f"#{idx + 1}"
                    doc_label = f"{label}{suffix}"
                    documents.append(document)
                    names.append(doc_label)
                    filenames.append(f"{file_path.stem}{suffix}")
    else:
        label = "news"
        for file_path in _supported_input_files(input_path):
            if not file_path.is_file():
                continue
            reader = DocumentReader(file_path)
            file_documents = reader.read_documents()
            for idx, document in enumerate(file_documents):
                suffix = "" if len(file_documents) == 1 else f"#{idx + 1}"
                doc_label = f"{label}{suffix}"
                documents.append(document)
                names.append(doc_label)
                filenames.append(f"{file_path.stem}{suffix}")
    return documents, names, filenames


def _supported_input_files(directory: Path) -> List[Path]:
    """Returns supported input files in stable order."""
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".txt"
        ),
        key=lambda path: path.name.lower(),
    )


def _persist_outputs(
    output_dir: Path,
    original_docs: Sequence[str],
    result: PipelineResult,
) -> Tuple[Dict[str, str], Dict[str, float]]:
    """Writes all pipeline outputs including sequences, vectors, and analysis to disk, measuring write times for each file using parallel execution."""
    output_dir.mkdir(parents=True, exist_ok=True)

    emit_tfidf_original = result.configuration.emit_tfidf_original
    outputs = {
        "sequences_text": output_dir / "token_sequences.txt",
        "sequences_numeric": output_dir / "token_id_sequences.txt",
        "sequences_json": output_dir / "token_sequences.json",
        "sequences_csv": output_dir / "token_sequences.csv",
        "bow_vectors": output_dir / "bow_vectors.txt",
        "tfidf_vectors": output_dir / "tfidf_vectors.txt",
        "documents_json": output_dir / "documents_payload.json",
        "run_manifest": output_dir / "run_manifest.json",
    }
    if emit_tfidf_original:
        outputs["tfidf_original"] = output_dir / "tfidf_tokens_full.txt"

    write_timings: Dict[str, float] = {}
    timing_lock = Lock()

    def timed_job(label: str, func) -> None:
        """Executes a write job and records its duration."""
        start = time.perf_counter()
        try:
            func()
        finally:
            duration = time.perf_counter() - start
            with timing_lock:
                write_timings[label] = duration

    job_specs = [
        (
            outputs["sequences_text"].name,
            lambda: SequenceWriter(outputs["sequences_text"], OutputFormat.PLAIN_TEXT).write_sequences(result.sequences),
        ),
        (
            outputs["sequences_numeric"].name,
            lambda: SequenceWriter(outputs["sequences_numeric"], OutputFormat.NUMERIC_SEQUENCES).write_sequences(result.sequences),
        ),
        (
            outputs["sequences_json"].name,
            lambda: SequenceWriter(outputs["sequences_json"], OutputFormat.JSON).write_sequences(result.sequences),
        ),
        (
            outputs["sequences_csv"].name,
            lambda: SequenceWriter(outputs["sequences_csv"], OutputFormat.CSV).write_sequences(result.sequences),
        ),
        (
            outputs["bow_vectors"].name,
            lambda: SequenceWriter(outputs["bow_vectors"]).write_vectors(result.bow_vectors, result.bow_feature_names),
        ),
        (
            outputs["tfidf_vectors"].name,
            lambda: SequenceWriter(outputs["tfidf_vectors"]).write_vectors(
                result.tfidf_vectors,
                result.tfidf_feature_names,
                calculator=result.tfidf_calculator,
                tf_formula=TFFormula.TERM_FREQUENCY,
                idf_formula=IDFFormula.IDF_SMOOTH,
            ),
        ),
        (
            outputs["documents_json"].name,
            lambda: SequenceWriter(outputs["documents_json"]).write_documents_json(result),
        ),
    ]
    if emit_tfidf_original:
        job_specs.append(
            (
                outputs["tfidf_original"].name,
                lambda: SequenceWriter(outputs["tfidf_original"]).write_tfidf_original_format(result),
            )
        )

    write_jobs = [
        (label, func)
        for label, func in job_specs
    ]

    with ThreadPoolExecutor(max_workers=min(6, len(write_jobs)) or 1) as executor:
        futures = [executor.submit(timed_job, label, func) for label, func in write_jobs]
        for future in futures:
            future.result()

    manifest_start = time.perf_counter()
    SequenceWriter(outputs["run_manifest"]).write_run_manifest(result, write_timings)
    write_timings[outputs["run_manifest"].name] = time.perf_counter() - manifest_start

    if write_timings:
        print("[Output] Files written:")
        for label in sorted(write_timings.keys()):
            print(f"  - {label}: {write_timings[label]:.3f}s")

    return {name: str(path) for name, path in outputs.items()}, write_timings


def _build_arg_parser() -> argparse.ArgumentParser:
    """Creates the CLI argument parser for headless pipeline execution, exposing configuration knobs for frequency thresholds, token length, BoW/TF-IDF behaviors, stopword removal, lemmatization, and output verbosity."""
    parser = argparse.ArgumentParser(description="Run the Python document-to-sequence pipeline.")
    parser.add_argument(
        "-i",
        "--input",
        default=str(DEFAULT_INPUT_DIR),
        help="Path to a directory of .txt files or a single text file to process.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where pipeline outputs will be written.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=1,
        help="Minimum frequency a token must have to be included in the vocabulary.",
    )
    parser.add_argument(
        "--min-token-length",
        type=int,
        default=1,
        help="Minimum token length to keep after tokenization.",
    )
    parser.add_argument(
        "--binary-bow",
        action="store_true",
        help="Use binary counts for Bag-of-Words vectors.",
    )
    parser.add_argument(
        "--sublinear-tf",
        action="store_true",
        help="Apply sublinear term frequency scaling for TF-IDF vectors.",
    )
    parser.add_argument(
        "--keep-stop-words",
        dest="remove_stop_words",
        action="store_false",
        help="Retain stop words instead of removing them.",
    )
    parser.add_argument(
        "--lemmatize",
        action="store_true",
        help="Enable the configured lemmatization step (enabled by default).",
    )
    parser.add_argument(
        "--emit-tfidf-original",
        action="store_true",
        help="Write the verbose TF-IDF token dump (enabled by default).",
    )
    parser.set_defaults(remove_stop_words=True, lemmatize=True, emit_tfidf_original=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the Doc2WSeq pipeline."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config = PipelineConfig(
            min_frequency=max(1, args.min_frequency),
            min_token_length=max(1, args.min_token_length),
            binary_bow=args.binary_bow,
            sublinear_tf=args.sublinear_tf,
            remove_stop_words=args.remove_stop_words,
            use_lemmatization=args.lemmatize,
            emit_tfidf_original=args.emit_tfidf_original,
            lemmatizer_type="lemminflect",
            spacy_model="en_core_web_sm",
        )

        input_path = Path(args.input).expanduser().resolve()
        output_dir = Path(args.output_dir).expanduser().resolve()
        outputs = run_pipeline_from_paths(input_path, output_dir, config)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    print("Pipeline completed. Outputs written:")
    for name, path in outputs.items():
        print(f"  {name:>16}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
