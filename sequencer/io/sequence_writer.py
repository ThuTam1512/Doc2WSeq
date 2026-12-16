from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from enum import Enum
from math import sqrt
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from ..model.document_sequence import DocumentSequence
from ..model.sequence_vector import SequenceVector
from ..vectorization.idf_formula import IDFFormula
from ..vectorization.tfidf_calculator import TFIDFCalculator
from ..vectorization.tf_formula import TFFormula


class OutputFormat(Enum):
    """Supported serialization formats for sequences."""

    PLAIN_TEXT = "plain_text"
    JSON = "json"
    CSV = "csv"
    NUMERIC_SEQUENCES = "numeric_sequences"


class SequenceWriter:
    """Persists sequences and vector outputs to disk in multiple formats, centralizing file layout decisions and supporting GUI-friendly exports."""

    def __init__(self, output_path: str | Path, output_format: OutputFormat = OutputFormat.PLAIN_TEXT) -> None:
        """Initializes the writer with a destination file path and default output format."""
        self._path = Path(output_path)
        self._format = output_format

    def write_sequences(self, sequences: Iterable[DocumentSequence]) -> None:
        """Writes sequences in the configured output format, ensuring directory existence and materializing iterables for safe multiple passes."""
        self._ensure_parent()
        seq_list = sequences if isinstance(sequences, list) else list(sequences)
        if self._format is OutputFormat.PLAIN_TEXT:
            self._write_sequences_plain_text(seq_list)
        elif self._format is OutputFormat.NUMERIC_SEQUENCES:
            self._write_sequences_numeric(seq_list)
        elif self._format is OutputFormat.CSV:
            self._write_sequences_csv(seq_list)
        elif self._format is OutputFormat.JSON:
            self._write_sequences_json(seq_list)
        else:
            raise ValueError(f"Unsupported output format: {self._format}")

    def write_tfidf_original_format(self, result: "PipelineResult") -> None:
        """Writes the pipeline's final tokens in a human-readable format for debugging, showing tokens per document."""
        tokens_per_line = 32
        self._ensure_parent()
        with self._path.open("w", encoding="utf-8", buffering=1_048_576) as handle:
            handle.write("=== TF-IDF TOKEN OUTPUT ===\n\n")
            for doc_index, sequence in enumerate(result.sequences, start=1):
                doc_lines: List[str] = []
                doc_lines.append(f"--- Document {doc_index} ---\n")
                filename = None
                if isinstance(sequence.metadata, dict):
                    filename = sequence.metadata.get("filename")

                if filename:
                    doc_lines.append(f"Document Name: {filename}\n")
                else:
                    doc_lines.append(f"Document Name: {sequence.document_id}\n")
                doc_lines.append(f"Document Label: {sequence.document_id}\n")

                doc_lines.append(f"Token Count: {sequence.token_count}\n")
                doc_lines.append("Tokens:\n")

                if sequence.tokens:
                    for start in range(0, len(sequence.tokens), tokens_per_line):
                        chunk = sequence.tokens[start : start + tokens_per_line]
                        doc_lines.append(" ".join(f"<{token}>" for token in chunk) + "\n")
                else:
                    doc_lines.append("<EMPTY>\n")

                doc_lines.append("\n" + "=" * 80 + "\n\n")
                handle.writelines(doc_lines)

    def write_tfidf_sequences(
        self,
        result: "PipelineResult",
        document_indices: Sequence[int],
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
        *,
        min_threshold: float = 0.0,
    ) -> None:
        """Export TF-IDF token sequences for selected documents.

        Each output document is written as a list of tokens annotated with TF-IDF
        values: `<token:value>`.

        Algorithm:
        - Validate document indices.
        - For each selected document:
          - For each token in its final token stream:
            - compute TF via `tf_formula`
            - compute IDF via `idf_formula`
            - multiply to TF-IDF
            - filter by `min_threshold`
          - Write the formatted sequence.
        """
        if not document_indices:
            raise ValueError("No document indices provided for TF-IDF export.")

        total_docs = len(result.sequences)
        valid_indices = sorted({idx for idx in document_indices if 0 <= idx < total_docs})
        if not valid_indices:
            raise ValueError("Provided document indices are out of range.")

        calculator = result.tfidf_calculator
        special_tokens = {"<PAD>", "<UNK>"}

        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            handle.write("=== TF-IDF SEQUENCE EXPORT ===\n")
            handle.write(f"TF Formula : {tf_formula.display_name}\n")
            handle.write(f"IDF Formula: {idf_formula.display_name}\n")
            handle.write(f"Min TF-IDF : {min_threshold:.4f}\n")
            handle.write(f"Documents  : {len(valid_indices)}\n")
            handle.write("=" * 80 + "\n\n")

            for order, doc_index in enumerate(valid_indices, start=1):
                sequence = result.sequences[doc_index]
                filename = None
                if isinstance(sequence.metadata, dict):
                    filename = sequence.metadata.get("filename")

                header = f"--- Document {order} (ID: {sequence.document_id}) ---\n"
                handle.write(header)
                if filename:
                    handle.write(f"Source     : {filename}\n")
                handle.write(f"Tokens kept: {sequence.token_count}\n")
                handle.write(
                    f"Formula    : {tf_formula.display_name} × {idf_formula.display_name}\n"
                )
                handle.write("TF-IDF Sequence:\n")

                formatted_tokens: List[str] = []
                for token in sequence.tokens:
                    if token in special_tokens:
                        continue
                    tf_val = calculator.get_tf_by_token(doc_index, token, tf_formula)
                    idf_val = calculator.get_idf_by_token(token, idf_formula)
                    tfidf_value = tf_val * idf_val
                    if tfidf_value < min_threshold:
                        continue
                    formatted_tokens.append(f"<{token}:{tfidf_value:.4f}>")

                if formatted_tokens:
                    handle.write(" ".join(formatted_tokens) + "\n")
                else:
                    handle.write("(No tokens exceed the TF-IDF threshold)\n")

                handle.write("\n" + "=" * 80 + "\n\n")

    def write_tfidf_sequences_id_format(
        self,
        result: "PipelineResult",
        document_indices: Sequence[int],
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
        *,
        min_threshold: float = 0.0,
    ) -> None:
        """Export TF-IDF sequences where tokens are represented by integer ids.

        Output token format: `<token_id:value>`.
        The TF-IDF values are computed using the provided TF and IDF formulas.
        """

        if not document_indices:
            raise ValueError("No document indices provided for TF-IDF export.")

        total_docs = len(result.sequences)
        valid_indices = sorted({idx for idx in document_indices if 0 <= idx < total_docs})
        if not valid_indices:
            raise ValueError("Provided document indices are out of range.")

        calculator = result.tfidf_calculator
        vocabulary = result.vocabulary
        special_tokens = {"<PAD>", "<UNK>"}

        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            handle.write("=== TF-IDF SEQUENCE EXPORT (ID FORMAT) ===\n")
            handle.write(f"TF Formula : {tf_formula.display_name}\n")
            handle.write(f"IDF Formula: {idf_formula.display_name}\n")
            handle.write(f"Min TF-IDF : {min_threshold:.4f}\n")
            handle.write(f"Documents  : {len(valid_indices)}\n")
            handle.write("=" * 80 + "\n\n")

            for order, doc_index in enumerate(valid_indices, start=1):
                sequence = result.sequences[doc_index]
                filename = None
                if isinstance(sequence.metadata, dict):
                    filename = sequence.metadata.get("filename")

                header = f"--- Document {order} (ID: {sequence.document_id}) ---\n"
                handle.write(header)
                if filename:
                    handle.write(f"Source     : {filename}\n")
                handle.write(f"Tokens kept: {sequence.token_count}\n")
                handle.write(
                    f"Formula    : {tf_formula.display_name} × {idf_formula.display_name}\n"
                )
                handle.write("TF-IDF Sequence (ID Format):\n")

                formatted_tokens: List[str] = []
                for token in sequence.tokens:
                    if token in special_tokens:
                        continue
                    tf_val = calculator.get_tf_by_token(doc_index, token, tf_formula)
                    idf_val = calculator.get_idf_by_token(token, idf_formula)
                    tfidf_value = tf_val * idf_val
                    if tfidf_value < min_threshold:
                        continue
                    token_id = vocabulary.get_index(token)
                    formatted_tokens.append(f"<{token_id}:{tfidf_value:.4f}>")

                if formatted_tokens:
                    handle.write(" ".join(formatted_tokens) + "\n")
                else:
                    handle.write("(No tokens exceed the TF-IDF threshold)\n")

                handle.write("\n" + "=" * 80 + "\n\n")

    def write_vectors(
        self,
        vectors: Iterable[SequenceVector],
        feature_names: List[str] | None = None,
        max_features: int = 10,
        *,
        calculator: "TFIDFCalculator" | None = None,
        tf_formula: "TFFormula" | None = None,
        idf_formula: "IDFFormula" | None = None,
    ) -> None:
        """Write vector outputs, optionally enriched with TF and IDF details.

        Supported inputs:
        - sparse vectors (`vector.sparse_vector`): mapping index -> value
        - dense vectors (`vector.dense_vector`): list/array of values

        Algorithm:
        - Derive a stable label for each vector (prefers tab-separated label convention).
        - If sparse:
          - iterate entries in index order
          - resolve index -> token name using `feature_names` when available
          - optionally compute TF and IDF using the provided calculator and formulas
        - If dense:
          - iterate non-zero positions
          - resolve index -> token name
        - Emit one line per document: `<label>\t<token_repr:...> <token_repr:...>`.
        """
        self._ensure_parent()
        is_tfidf_export = calculator is not None and tf_formula is not None and idf_formula is not None
        with self._path.open("w", encoding="utf-8") as handle:
            if is_tfidf_export:
                handle.write("=== DOCUMENT SEQUENCE VECTORS (raw and L2-normalized TF-IDF) ===\n\n")
            else:
                handle.write("=== BAG-OF-WORDS VECTORS ===\n\n")
            document_index_counter = 0
            for vector in vectors:
                parts = str(vector.document_id).split('\t', 1)
                if len(parts) == 2:
                    label, _ = parts
                else:
                    label = vector.document_id

                token_entries: List[str] = []
                if vector.sparse_vector:
                    emit_tf_idf = calculator is not None and tf_formula is not None and idf_formula is not None
                    for index, value in sorted(vector.sparse_vector.items(), key=lambda it: it[0]):
                        token_name = None
                        if feature_names and 0 <= index < len(feature_names):
                            token_name = feature_names[index]
                        if token_name is not None and not str(token_name).strip():
                            continue
                        token_repr = token_name if token_name is not None else str(index)
                        if emit_tf_idf:
                            if token_name is not None:
                                tf_val = calculator.get_tf_by_token(document_index_counter, token_name, tf_formula)
                                idf_val = calculator.get_idf_by_token(token_name, idf_formula)
                            else:
                                tf_val = calculator.get_tf(document_index_counter, index, tf_formula)
                                idf_val = calculator.get_idf(index, idf_formula)
                            tfidf_raw = tf_val * idf_val
                            token_entries.append(
                                f"<{token_repr}:TF={tf_val:.6f}|IDF={idf_val:.6f}"
                                f"|TFIDF_RAW={tfidf_raw:.6f}|TFIDF_L2={value:.6f}>"
                            )
                        else:
                            token_entries.append(f"<{token_repr}:{value:.6f}>")
                elif vector.dense_vector is not None and feature_names is not None:
                    for index, value in enumerate(vector.dense_vector):
                        if value == 0.0:
                            continue
                        token_name = feature_names[index] if 0 <= index < len(feature_names) else str(index)
                        if calculator is not None and tf_formula is not None and idf_formula is not None:
                            if token_name is not None:
                                tf_val = calculator.get_tf_by_token(document_index_counter, token_name, tf_formula)
                                idf_val = calculator.get_idf_by_token(token_name, idf_formula)
                            else:
                                tf_val = calculator.get_tf(document_index_counter, index, tf_formula)
                                idf_val = calculator.get_idf(index, idf_formula)
                            tfidf_raw = tf_val * idf_val
                            token_entries.append(
                                f"<{token_name}:TF={tf_val:.6f}|IDF={idf_val:.6f}"
                                f"|TFIDF_RAW={tfidf_raw:.6f}|TFIDF_L2={value:.6f}>"
                            )
                        else:
                            token_entries.append(f"<{token_name}:{value:.6f}>")
                else:
                    handle.write(vector.to_formatted_string(max_features, feature_names))
                    handle.write("\n" + "=" * 80 + "\n\n")
                    continue

                if token_entries:
                    handle.write(f"{label}\t{' '.join(token_entries)}\n")
                else:
                    handle.write(f"{label}\t(No non-zero TF-IDF values)\n")
                document_index_counter += 1

            handle.write("\n" + "=" * 80 + "\n")

    def write_tfidf_all_formulas(self, calculator: TFIDFCalculator) -> None:
        """Write an analysis report of TF and IDF values for all supported formulas.

        Algorithm:
        - Emit vocabulary and corpus size.
        - For each document:
          - For each term occurring in that document:
            - compute TF under each TF formula
            - compute IDF under each IDF formula
            - write the numeric values for inspection.
        """
        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            handle.write("=" * 100 + "\n")
            handle.write("TF-IDF ANALYSIS WITH ALL FORMULAS\n")
            handle.write("Based on: https://en.wikipedia.org/wiki/Tf-idf\n")
            handle.write("=" * 100 + "\n\n")

            handle.write(f"Vocabulary Size: {calculator.get_vocabulary_size()}\n")
            handle.write(f"Total Documents: {calculator.get_total_documents()}\n\n")

            handle.write("=== TERM FREQUENCY (TF) FORMULAS ===\n")
            for formula in TFFormula:
                handle.write(f"- {formula.display_name}: {formula.formula}\n")
            handle.write("\n=== INVERSE DOCUMENT FREQUENCY (IDF) FORMULAS ===\n")
            for formula in IDFFormula:
                handle.write(f"- {formula.display_name}: {formula.formula}\n")
            handle.write("\n" + "=" * 100 + "\n\n")

            for doc_index in range(calculator.get_total_documents()):
                handle.write(f"Document {doc_index + 1}\n")
                handle.write("-" * 60 + "\n")
                handle.write(
                    f"Total Terms: {calculator.get_total_terms_in_document(doc_index)} | "
                    f"Max Term Count: {calculator.get_max_term_count_in_document(doc_index)}\n\n"
                )

                for term_index, token in enumerate(calculator.get_vocabulary()):
                    term_count = calculator.get_term_count(doc_index, token)
                    if term_count == 0:
                        continue
                    handle.write(f"Term: '{token}' (index {term_index})\n")
                    handle.write(f"  Raw Count: {term_count}\n")
                    handle.write(
                        f"  Document Frequency: {calculator.get_document_frequency(token)} / {calculator.get_total_documents()}\n"
                    )
                    handle.write("  TF values:\n")
                    for tf_formula in TFFormula:
                        value = calculator.get_tf(doc_index, term_index, tf_formula)
                        handle.write(f"    {tf_formula.display_name:<35}: {value:.6f}\n")
                    handle.write("  IDF values:\n")
                    for idf_formula in IDFFormula:
                        value = calculator.get_idf(term_index, idf_formula)
                        handle.write(f"    {idf_formula.display_name:<45}: {value:.6f}\n")
                    handle.write("\n")
                handle.write("\n")

            handle.write("=" * 100 + "\n")
            handle.write("END OF TF-IDF ANALYSIS\n")
            handle.write("=" * 100 + "\n")

    def _ensure_parent(self) -> None:
        """Ensure the destination directory exists."""
        if self._path.parent:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_token_values(token_values: Dict[str, float]) -> Dict[str, float]:
        r"""L2-normalize TF-IDF values.

        Algorithm:
        - Compute $\|v\|_2 = \sqrt{\sum_i v_i^2}$.
        - If the norm is zero, return the original values.
        - Otherwise return `v_i / norm`.
        """
        if not token_values:
            return {}
        norm = sqrt(sum(value * value for value in token_values.values()))
        if norm == 0.0:
            return dict(token_values)
        return {token: value / norm for token, value in token_values.items()}

    def _write_sequences_plain_text(self, sequences: List[DocumentSequence]) -> None:
        """Write one document per line as `label<TAB>token token token`."""
        with self._path.open("w", encoding="utf-8") as handle:
            for sequence in sequences:
                parts = sequence.document_id.split('\t', 1)
                if len(parts) == 2:
                    label, _ = parts
                    data = ' '.join(sequence.tokens)
                    handle.write(f"{label}\t{data}\n")
                else:
                    data = ' '.join(sequence.tokens)
                    handle.write(f"{sequence.document_id}\t{data}\n")

    def write_sequences_with_tfidf(
        self,
        result: "PipelineResult",
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
        token_type: str = "name",
        *,
        min_threshold: float = 0.0,
    ) -> None:
        """Write one TF-IDF sequence per document as a single line.

        Each line format:
        - `<label>\t<token_repr:tfidf> <token_repr:tfidf> ...`

        Algorithm:
        - For each document:
          - Deduplicate tokens (first occurrence wins).
          - Compute TF-IDF from the calculator.
          - Filter by `min_threshold`.
          - L2-normalize the kept values.
          - Emit tokens either by name or by integer id (`token_type`).
        """
        calculator = result.tfidf_calculator
        vocabulary = result.vocabulary
        special_tokens = {"<PAD>", "<UNK>"}

        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            for doc_index, sequence in enumerate(result.sequences):
                filename = None
                if isinstance(sequence.metadata, dict):
                    filename = sequence.metadata.get("filename")
                label = filename or f"doc_{sequence.document_id}"

                token_values: Dict[str, float] = {}
                for token in sequence.tokens:
                    if token in special_tokens or token in token_values:
                        continue
                    tf_val = calculator.get_tf_by_token(doc_index, token, tf_formula)
                    idf_val = calculator.get_idf_by_token(token, idf_formula)
                    tfidf_value = tf_val * idf_val
                    if tfidf_value < min_threshold:
                        continue
                    token_values[token] = tfidf_value

                normalized_values = self._normalize_token_values(token_values)
                tokens_out: List[str] = []
                for token, tfidf_value in normalized_values.items():
                    if token_type == "id":
                        token_repr = str(vocabulary.get_index(token))
                    else:
                        token_repr = token
                    tokens_out.append(f"<{token_repr}:{tfidf_value:.4f}>")

                if tokens_out:
                    handle.write(f"{label}\t{' '.join(tokens_out)}\n")
                else:
                    handle.write(f"{label}\t(No tokens exceed threshold)\n")

    def _write_sequences_numeric(self, sequences: List[DocumentSequence]) -> None:
        """Write one document per line as `label<TAB>id id id` integer sequences."""
        with self._path.open("w", encoding="utf-8") as handle:
            for sequence in sequences:
                parts = sequence.document_id.split('\t', 1)
                if len(parts) == 2:
                    label, _ = parts
                    data = ' '.join(str(value) for value in sequence.integer_sequence)
                    handle.write(f"{label}\t{data}\n")
                else:
                    data = ' '.join(str(value) for value in sequence.integer_sequence)
                    handle.write(f"{sequence.document_id}\t{data}\n")

    def _write_sequences_csv(self, sequences: List[DocumentSequence]) -> None:
        """Write sequences to CSV with columns `label` and `data`."""
        with self._path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow([
                "label",
                "data",
            ])
            for sequence in sequences:
                parts = sequence.document_id.split('\t', 1)
                label = parts[0] if len(parts) == 2 else sequence.document_id
                data = ' '.join(sequence.tokens)
                writer.writerow([label, data])

    def _write_sequences_json(self, sequences: List[DocumentSequence]) -> None:
        """Write sequences to JSON as `{documents: [...], total_documents: N}`."""
        documents = []
        for sequence in sequences:
            parts = sequence.document_id.split('\t', 1)
            if len(parts) == 2:
                label, _ = parts
                data = sequence.tokens
            else:
                label = sequence.document_id
                data = sequence.tokens
            documents.append({
                "label": label,
                "data": data
            })
        serialised = {
            "documents": documents,
            "total_documents": len(sequences),
        }
        self._path.write_text(json.dumps(serialised, indent=2), encoding="utf-8")

    def write_documents_json(self, result: "PipelineResult") -> None:
        """Serialises per-document pipeline outputs including preprocessing stages, integer sequences, and per-token TF-IDF scores into a JSON payload for downstream GUI or API consumption."""
        calc = result.tfidf_calculator
        vocab = result.vocabulary
        tf_formula = TFFormula.TERM_FREQUENCY
        idf_formula = IDFFormula.IDF_SMOOTH
        special = {"<PAD>", "<UNK>"}
        tfidf_feature_indices = {
            token: index for index, token in enumerate(result.tfidf_feature_names)
        }

        documents: list[dict[str, object]] = []
        for doc_idx, seq in enumerate(result.sequences):
            meta = seq.metadata if isinstance(seq.metadata, dict) else {}

            tokenized_list = list(meta.get("tokens_tokenized") or [])
            lemmatized_list = list(meta.get("tokens_lemmatized") or [])
            stopword_list = list(meta.get("tokens_stopword") or [])

            tfidf_items: list[dict[str, object]] = []
            l2_vector = result.tfidf_vectors[doc_idx].sparse_vector or {}
            seen_tokens: set[str] = set()
            for token in seq.tokens:
                if token in special or token in seen_tokens:
                    continue
                seen_tokens.add(token)
                tf_val = calc.get_tf_by_token(doc_idx, token, tf_formula)
                idf_val = calc.get_idf_by_token(token, idf_formula)
                tfidf_items.append(
                    {
                        "token": token,
                        "token_id": vocab.get_index(token),
                        "tfidf": round(tf_val * idf_val, 6),
                        "tfidf_l2": round(
                            l2_vector.get(tfidf_feature_indices.get(token, -1), 0.0),
                            6,
                        ),
                    }
                )

            tfidf_items.sort(key=lambda x: (x["token_id"], x["token"]))

            token_ids = list(seq.integer_sequence)
            filename = meta.get("filename")
            doc_label = f"Document #{doc_idx + 1} ({filename})" if filename else f"Document #{doc_idx + 1}"
            documents.append(
                {
                    "doc_index": doc_idx,
                    "document": doc_label,
                    "document_id": seq.document_id,
                    "filename": filename,
                    "original_text": seq.original_text,
                    "preprocessed_text": meta.get("preprocessed", ""),
                    "after_tokenize": " ".join(tokenized_list),
                    "after_lemma": " ".join(lemmatized_list),
                    "after_stopword": " ".join(stopword_list),
                    "token_id_list": token_ids,
                    "token_id_string": " ".join(str(x) for x in token_ids),
                    "tfidf": tfidf_items,
                    "tf_formula": tf_formula.display_name,
                    "idf_formula": idf_formula.display_name,
                    "tfidf_value_modes": ["Raw TF-IDF", "L2-normalized TF-IDF"],
                }
            )

        payload = {
            "version": 1,
            "generated_at": time.time(),
            "tf_formula": tf_formula.display_name,
            "idf_formula": idf_formula.display_name,
            "documents": documents,
        }

        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def write_run_manifest(self, result: "PipelineResult", write_timings: Dict[str, float]) -> None:
        """Persists a reproducibility manifest capturing formulas, corpus statistics, configuration, and timing data suitable for research publication artifacts."""
        local_now = datetime.now().astimezone()
        payload = {
            "schema_version": 1,
            "generated_at_utc": local_now.isoformat(),
            "generated_timezone": str(local_now.tzinfo),
            "formulas": {
                "tf": TFFormula.TERM_FREQUENCY.formula,
                "idf": IDFFormula.IDF_SMOOTH.formula,
                "tf_name": TFFormula.TERM_FREQUENCY.display_name,
                "idf_name": IDFFormula.IDF_SMOOTH.display_name,
            },
            "corpus": {
                "documents": len(result.sequences),
                "vocabulary_size": result.vocabulary.get_size(),
                "bow_features": len(result.bow_feature_names),
                "tfidf_features": len(result.tfidf_feature_names),
            },
            "configuration": result.configuration.to_dict(),
            "timings": {
                "pipeline_steps": dict(result.timings),
                "output_write_seconds": dict(write_timings),
            },
        }
        self._ensure_parent()
        with self._path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
