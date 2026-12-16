from __future__ import annotations

import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import Dict, Iterable, List, Sequence, Any, Tuple

from ..encoding.integer_encoder import IntegerEncoder
from ..encoding.vocabulary import Vocabulary
from ..model.document_sequence import DocumentSequence
from ..model.sequence_vector import SequenceVector, VectorizationType
from typing import Optional
from ..stopwords.stop_word_filter import StopWordFilter


from ..preprocessing.text_preprocessor import TextPreprocessor, TextPreprocessorConfig
from ..preprocessing.tokenizer import Tokenizer
from ..preprocessing.spell_corrector import SpellCorrector, SpellCorrectorConfig
from ..vectorization.bag_of_words_vectorizer import BagOfWordsVectorizer
from ..vectorization.tfidf_calculator import TFIDFCalculator
from ..vectorization.tfidf_vectorizer import TfidfVectorizer


def _preprocess_chunk(args: Tuple[TextPreprocessor, List[str]]) -> List[str]:
    """Helper for parallel preprocessing of document chunks."""
    preprocessor, docs = args
    return preprocessor.preprocess_all(docs)

def _tokenize_chunk(args: Tuple[Tokenizer, List[str]]) -> List[List[str]]:
    """Helper for parallel tokenization of document chunks."""
    tokenizer, docs = args
    return tokenizer.tokenize_all(docs)

def _filter_chunk(args: Tuple[StopWordFilter, List[List[str]]]) -> List[List[str]]:
    """Helper for parallel stopword filtering of token lists."""
    filter_obj, docs = args
    return filter_obj.filter_all(docs)

def _lemmatize_chunk(args: Tuple[object, List[List[str]]]) -> List[List[str]]:
    """Helper for parallel lemmatization of token lists."""
    lemmatizer, docs = args
    return lemmatizer.lemmatize_documents(docs)

def _spellcheck_chunk(args: Tuple[SpellCorrector, List[List[str]]]) -> List[List[str]]:
    """Helper for parallel spell correction of token lists."""
    corrector, docs = args
    return corrector.correct_documents(docs)

def _sanitize_documents(docs: Sequence[Sequence[str]]) -> List[List[str]]:
    """Removes empty or whitespace-only tokens from document token lists."""
    sanitized: List[List[str]] = []
    for tokens in docs:
        sanitized.append([t for t in tokens if t and t.strip()])
    return sanitized

def _lowercase_documents(docs: Sequence[Sequence[str]]) -> List[List[str]]:
    """Applies case-folding to all tokens across the corpus in a single vectorised pass."""
    return [[t.lower() for t in tokens] for tokens in docs]


@dataclass(slots=True)
class _DocumentStatistics:
    """Aggregated corpus-level statistics required by the vectorisation and vocabulary stages."""
    term_counters: List[Counter[str]]
    total_terms: List[int]
    max_term_counts: List[int]
    document_frequencies: Counter[str]
    bow_vocabulary_tokens: List[str]
    corpus_token_counts: Counter[str]


@dataclass(slots=True)
class PipelineConfig:
    lowercase: bool = True
    remove_html: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_punctuation: bool = True
    remove_stop_words: bool = True
    stopword_language: str = "en"
    stopword_source: str = "custom"
    use_lemmatization: bool = True
    min_token_length: int = 1
    min_frequency: int = 1
    binary_bow: bool = False
    sublinear_tf: bool = False
    emit_tfidf_original: bool = False
    lemmatizer_type: str = "lemminflect"
    spacy_model: Optional[str] = "en_core_web_sm"
    stanza_model: Optional[str] = None

    enable_spellcheck: bool = False
    spellcheck_max_edit_distance: int = 1
    spellcheck_min_token_length: int = 4

    def to_text_preprocessor_config(self) -> TextPreprocessorConfig:
        """Converts pipeline configuration to text preprocessor settings."""
        return TextPreprocessorConfig(
          lowercase=False,
          remove_html=self.remove_html,
          remove_urls=self.remove_urls,
          remove_emails=self.remove_emails,
          remove_non_words=self.remove_punctuation,
        )

    def to_dict(self) -> Dict[str, object]:
        """Serializes configuration to a dictionary for output."""
        return {
          "lowercase": self.lowercase,
          "remove_html": self.remove_html,
          "remove_urls": self.remove_urls,
          "remove_emails": self.remove_emails,
          "remove_punctuation": self.remove_punctuation,
          "remove_stop_words": self.remove_stop_words,
          "stopword_language": self.stopword_language,
          "stopword_source": self.stopword_source,
          "use_lemmatization": self.use_lemmatization,
          "min_token_length": self.min_token_length,
          "min_frequency": self.min_frequency,
          "binary_bow": self.binary_bow,
          "sublinear_tf": self.sublinear_tf,
          "emit_tfidf_original": self.emit_tfidf_original,
          "enable_spellcheck": self.enable_spellcheck,
          "spellcheck_max_edit_distance": self.spellcheck_max_edit_distance,
          "spellcheck_min_token_length": self.spellcheck_min_token_length,
        }


@dataclass(slots=True)
class PipelineResult:
    sequences: List[DocumentSequence]
    bow_vectors: List[SequenceVector]
    tfidf_vectors: List[SequenceVector]
    vocabulary: Vocabulary
    bow_feature_names: List[str]
    tfidf_feature_names: List[str]
    tfidf_calculator: TFIDFCalculator
    configuration: PipelineConfig
    timings: Dict[str, float] = field(default_factory=dict)
    write_timings: Dict[str, float] = field(default_factory=dict)

    def print_summary(self) -> None:
        """Prints a summary of pipeline results including document count and configuration."""
        print("\n[Summary]")
        print(
            f"  documents={len(self.sequences)} | "
            f"vocabulary={self.vocabulary.get_size()} | "
            f"bow_features={len(self.bow_feature_names)} | "
            f"tfidf_features={len(self.tfidf_feature_names)}"
        )
        print(
            f"  lemmatization={self.configuration.use_lemmatization} | "
            f"stopwords_removed={self.configuration.remove_stop_words} | "
            f"sublinear_tf={self.configuration.sublinear_tf}"
        )


class SequencingPipeline:
    """Run the full document-to-sequence pipeline.

    The pipeline transforms raw documents into:
    - cleaned text
    - token streams (tokenize → lemmatize → stopword filter)
    - an integer-encoded sequence per document
    - Bag-of-Words vectors
    - TF-IDF vectors + calculator for formula evaluation

    The `execute` method is intentionally step-oriented and prints progress.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        """Initializes pipeline components based on configuration."""
        self.config = config or PipelineConfig()
        self.preprocessor = TextPreprocessor(self.config.to_text_preprocessor_config())
        self.tokenizer = Tokenizer(self.config.min_token_length)

        self.spell_corrector: Optional[SpellCorrector] = None
        if self.config.enable_spellcheck:
          self.spell_corrector = SpellCorrector(
              language=self.config.stopword_language,
              config=SpellCorrectorConfig(
                  max_edit_distance=max(0, int(self.config.spellcheck_max_edit_distance)),
                  min_token_length=max(1, int(self.config.spellcheck_min_token_length)),
              ),
          )
          if not self.spell_corrector.available:
              print("Warning: spellcheck enabled but 'pyspellchecker' is not available; skipping spell correction.")
              self.spell_corrector = None
        self.stop_word_filter = StopWordFilter(
          language=self.config.stopword_language,
          source=self.config.stopword_source,
          assume_lowercase=self.config.lowercase,
        )
        self.lemmatizer: Optional[object] = None
        self.vocabulary = Vocabulary(
          min_frequency=self.config.min_frequency, unknown_token="<UNK>", padding_token="<PAD>"
        )
        self.encoder = IntegerEncoder(self.vocabulary)
        self.bow_vectorizer = BagOfWordsVectorizer(binary=self.config.binary_bow)
        self.tfidf_vectorizer = TfidfVectorizer(use_sublinear_tf=self.config.sublinear_tf)
        self.tfidf_calculator = TFIDFCalculator()
        self._worker_count = max(1, min(16, cpu_count()))
        self._parallel_threshold = 256

    def _ensure_lemmatizer_initialized(self) -> None:
        """Lazily initializes the lemmatizer based on configuration."""
        if not self.config.use_lemmatization:
          return
        if self.lemmatizer is not None:
          return

        try:
          t = (self.config.lemmatizer_type or "lemminflect").lower()
          spacy_model = self.config.spacy_model
          if spacy_model and "_" not in spacy_model and len(spacy_model) <= 3:
              spacy_model = f"en_core_web_{spacy_model}"
          if t in {"lemminflect", "lemminflect-ptb", "lemminflect_ptb"}:
              from ..lemmatizers.lemmatizer_lemmaInflect import LemmInflectPTB
              if not spacy_model:
                  print("Warning: spacy_model must be provided for lemminflect lemmatizer; skipping initialization.")
                  self.lemmatizer = None
              else:
                  self.lemmatizer = LemmInflectPTB(spacy_model)
          else:
              print(f"Warning: unknown lemmatizer type '{self.config.lemmatizer_type}'; skipping initialization.")
              self.lemmatizer = None
        except Exception as exc:
          print(f"Warning: failed to initialize lemmatizer '{self.config.lemmatizer_type}': {exc}")
          self.lemmatizer = None

    def _parallel_map(
        self,
        func,
        processor,
        data: Sequence[Any],
        desc: str = "",
        *,
        parallel: bool = True,
    ) -> List[Any]:
        """Maps a processor function over data using parallel execution when beneficial."""
        data_list = list(data)
        total = len(data_list)
        if not parallel or total < self._parallel_threshold or self._worker_count == 1:
          return func((processor, data_list))

        chunk_size = max(32, total // (self._worker_count * 4))
        chunks = [data_list[i : i + chunk_size] for i in range(0, total, chunk_size)]
        chunk_sizes = [len(chunk) for chunk in chunks]
        results: List[List[Any] | None] = [None] * len(chunks)

        try:
          with ThreadPoolExecutor(max_workers=self._worker_count) as executor:
              future_to_idx = {
                  executor.submit(func, (processor, chunk)): idx
                  for idx, chunk in enumerate(chunks)
              }
              for future in as_completed(future_to_idx):
                  idx = future_to_idx[future]
                  chunk_result = future.result() or []
                  results[idx] = chunk_result
        except Exception as exc:
          print(f"Threaded execution failed, falling back to serial execution: {exc}")
          return func((processor, data_list))
        flattened: List[Any] = []
        for chunk in results:
          if chunk:
              flattened.extend(chunk)
        return flattened

    def execute(
        self,
        raw_documents: Sequence[str],
        document_names: Sequence[str] | None = None,
        document_filenames: Sequence[str] | None = None,
    ) -> PipelineResult:
        """Executes the full document-to-sequence pipeline and returns structured results."""
        print(f"\n[Pipeline] Processing {len(raw_documents)} documents with {cpu_count()} CPU cores")

        step_timings: Dict[str, float] = {}

        raw_tokens = [doc.split() for doc in raw_documents]

        print("[Step 1/6] Text Preprocessing...")
        step_start = time.perf_counter()
        preprocessed_docs = self._parallel_map(_preprocess_chunk, self.preprocessor, raw_documents, "Preprocessing")
        step_timings["step_preprocessing"] = time.perf_counter() - step_start
        print("  ✓ Completed: Applied cleaning and normalization\n")

        if self.config.use_lemmatization:
          self._ensure_lemmatizer_initialized()
          if self.lemmatizer is not None:
              self.lemmatizer.set_known_words(self.preprocessor.protected_words)

        print("[Step 2/6] Tokenization...")
        step_start = time.perf_counter()
        tokenized_docs: List[List[str]] = self._parallel_map(
          _tokenize_chunk,
          self.tokenizer,
          preprocessed_docs,
          "Tokenization",
        )
        tokenized_docs = _sanitize_documents(tokenized_docs)
        total_tokens = sum(len(tokens) for tokens in tokenized_docs)
        step_timings["step_tokenization"] = time.perf_counter() - step_start
        print(f"  ✓ Completed: Generated {total_tokens} tokens\n")

        if self.spell_corrector is not None:
          print("[Step 2.5/6] Spell Correction (conservative)...")
          step_start = time.perf_counter()
          tokenized_docs = self._parallel_map(
              _spellcheck_chunk,
              self.spell_corrector,
              tokenized_docs,
              "Spell Correction",
              parallel=False,
          )
          step_timings["step_spellcheck"] = time.perf_counter() - step_start
          print("  ✓ Completed: Corrected misspellings (distance ≤ 1)\n")

        print("[Step 3/6] Lemmatization...")
        step_start = time.perf_counter()
        if self.config.use_lemmatization:
          if self.lemmatizer is None:
              print("  ✓ Skipped (no lemmatizer available)\n")
              lemmatized_docs = tokenized_docs
          else:
              lemmatized_docs = self._parallel_map(
                  _lemmatize_chunk,
                  self.lemmatizer,
                  tokenized_docs,
                  "Lemmatization",
                  parallel=True,
              )
              print("  ✓ Completed: Converted tokens to root forms\n")
        else:
          print("  ✓ Skipped (disabled)\n")
          lemmatized_docs = tokenized_docs
        step_timings["step_lemmatization"] = time.perf_counter() - step_start

        if self.config.lowercase:
          lemmatized_docs = _lowercase_documents(lemmatized_docs)

        print("[Step 4/6] Stop Word Filtering...")
        step_start = time.perf_counter()
        if self.config.remove_stop_words:
          filtered_docs = self._parallel_map(
              _filter_chunk,
              self.stop_word_filter,
              lemmatized_docs,
              "Stop Word Filtering",
          )
        else:
          filtered_docs = lemmatized_docs
        filtered_docs = _sanitize_documents(filtered_docs)
        tokens_after_filter = sum(len(tokens) for tokens in filtered_docs)
        step_timings["step_stop_word_filtering"] = time.perf_counter() - step_start
        print(f"  ✓ Completed: Removed non-essential tokens; retained {tokens_after_filter} tokens\n")

        processed_docs = filtered_docs

        print("[Step 5/6] Vocabulary Construction & Integer Encoding...")
        step_start = time.perf_counter()
        stats = self._collect_document_statistics(processed_docs)
        self.vocabulary.build_from_token_list(stats.bow_vocabulary_tokens, stats.corpus_token_counts)
        integer_sequences = self.encoder.encode_all(processed_docs)
        step_timings["step_vocabulary_encoding"] = time.perf_counter() - step_start
        print("  ✓ Completed: Encoded to integer sequences\n")

        print("[Step 6/6] Vectorization (BoW + TF-IDF)...")
        step_start = time.perf_counter()
        active_vocab_tokens = [
          token for token in stats.bow_vocabulary_tokens if self.vocabulary.contains(token)
        ]
        self.bow_vectorizer.set_vocabulary(active_vocab_tokens)
        bow_vectors_sparse = self.bow_vectorizer.transform_from_counters(stats.term_counters)
        step_timings["step_bow_vectorization"] = time.perf_counter() - step_start
        print("  ✓ Completed: Generated BoW vectors")

        step_start = time.perf_counter()
        total_documents = len(processed_docs)
        self.tfidf_vectorizer.initialize(
          active_vocab_tokens,
          stats.document_frequencies,
          total_documents,
        )
        tfidf_vectors_sparse = self.tfidf_vectorizer.transform_from_counters(
          stats.term_counters,
          stats.total_terms,
        )
        self.tfidf_calculator.fit_from_counters(
          stats.term_counters,
          self.vocabulary,
          stats.document_frequencies,
          stats.total_terms,
          stats.max_term_counts,
        )
        step_timings["step_tfidf_vectorization"] = time.perf_counter() - step_start
        print("  ✓ Completed: Generated TF-IDF vectors and formula breakdowns\n")

        packaging_start = time.perf_counter()
        sequences = self._build_document_sequences(
          raw_documents,
          preprocessed_docs,
          processed_docs,
          integer_sequences,
          raw_tokens,
          tokenized_docs,
          lemmatized_docs,
          filtered_docs,
          document_names,
          document_filenames,
        )
        bow_sequence_vectors = self._build_sequence_vectors(
          bow_vectors_sparse,
          VectorizationType.BAG_OF_WORDS,
          self.bow_vectorizer.get_vocabulary_size(),
          [seq.document_id for seq in sequences],
        )
        tfidf_sequence_vectors = self._build_sequence_vectors(
          tfidf_vectors_sparse,
          VectorizationType.TF_IDF,
          self.tfidf_vectorizer.get_vocabulary_size(),
          [seq.document_id for seq in sequences],
        )
        step_timings["step_sequence_packaging"] = time.perf_counter() - packaging_start

        print("[Pipeline] Completed successfully\n")

        return PipelineResult(
          sequences=sequences,
          bow_vectors=bow_sequence_vectors,
          tfidf_vectors=tfidf_sequence_vectors,
          vocabulary=self.vocabulary,
          bow_feature_names=self.bow_vectorizer.get_feature_names(),
          tfidf_feature_names=self.tfidf_vectorizer.get_feature_names(),
          tfidf_calculator=self.tfidf_calculator,
          configuration=self.config,
          timings=step_timings,
        )

    def _build_document_sequences(
        self,
        raw_docs: Sequence[str],
        preprocessed_docs: Sequence[str],
        processed_tokens: Sequence[Sequence[str]],
        integer_sequences: Sequence[Sequence[int]],
        raw_tokens: Sequence[Sequence[str]],
        tokenized_tokens: Sequence[Sequence[str]],
        lemmatized_tokens: Sequence[Sequence[str]],
        stopword_tokens: Sequence[Sequence[str]],
        document_names: Sequence[str] | None,
        document_filenames: Sequence[str] | None,
    ) -> List[DocumentSequence]:
        """Packages pipeline artifacts into DocumentSequence objects for each document."""
        def _reuse_or_list(values: Sequence[Any], index: int) -> List[Any]:
            if index >= len(values):
                return []
            value = values[index]
            return value if isinstance(value, list) else list(value)

        sequences: List[DocumentSequence] = []
        for idx, original_text in enumerate(raw_docs):
          name = document_names[idx] if document_names and idx < len(document_names) else f"doc_{idx}"
          filename = (
              document_filenames[idx]
              if document_filenames and idx < len(document_filenames)
              else name
          )
          raw_token_list = _reuse_or_list(raw_tokens, idx)
          tokenized_list = _reuse_or_list(tokenized_tokens, idx)
          lemmatized_list = _reuse_or_list(lemmatized_tokens, idx)
          stopword_list = _reuse_or_list(stopword_tokens, idx)
          processed_list = _reuse_or_list(processed_tokens, idx)
          integer_list = _reuse_or_list(integer_sequences, idx)
          sequence = DocumentSequence(
              document_id=name,
              original_text=original_text,
              tokens=processed_list,
              integer_sequence=integer_list,
              metadata={
                  "preprocessed": preprocessed_docs[idx],
                    "tokens_raw": raw_token_list,
                    "tokens_tokenized": tokenized_list,
                  "tokens_lemmatized": lemmatized_list,
                  "tokens_stopword": stopword_list,
                    "original_token_count": len(raw_token_list),
                  "filtered_token_count": len(processed_list),
                  **({"filename": filename} if filename else {}),
              },
          )
          sequences.append(sequence)
        return sequences

    def _build_sequence_vectors(
        self,
        sparse_vectors: Sequence[Dict[int, float]],
        vector_type: VectorizationType,
        vocabulary_size: int,
        document_ids: Sequence[str] | None = None,
    ) -> List[SequenceVector]:
        """Wraps sparse vector mappings into SequenceVector objects."""
        vectors: List[SequenceVector] = []
        for idx, sparse in enumerate(sparse_vectors):
            document_id = (
                document_ids[idx]
                if document_ids is not None and idx < len(document_ids)
                else f"doc_{idx}"
            )
            vectors.append(
                SequenceVector(
                    document_id=document_id,
                sparse_vector=sparse if isinstance(sparse, dict) else dict(sparse),
                    vector_type=vector_type,
                    metadata={"vocabulary_size": vocabulary_size},
                )
            )
        return vectors

    def _collect_document_statistics(self, documents: Sequence[Sequence[str]]) -> _DocumentStatistics:
        """Computes per-document term frequencies, corpus-wide document frequencies, and aggregated token counts in a single pass over the corpus."""
        term_counters: List[Counter[str]] = []
        total_terms: List[int] = []
        max_term_counts: List[int] = []
        document_frequencies: Counter[str] = Counter()
        corpus_token_counts: Counter[str] = Counter()
        ordered_tokens: OrderedDict[str, None] = OrderedDict()

        for tokens in documents:
          counter = Counter(tokens)
          term_counters.append(counter)
          total_terms.append(len(tokens))
          max_term_counts.append(max(counter.values(), default=0))
          corpus_token_counts.update(counter)
          for token in counter:
              document_frequencies[token] += 1
              ordered_tokens.setdefault(token, None)

        return _DocumentStatistics(
          term_counters=term_counters,
          total_terms=total_terms,
          max_term_counts=max_term_counts,
          document_frequencies=document_frequencies,
          bow_vocabulary_tokens=list(ordered_tokens.keys()),
          corpus_token_counts=corpus_token_counts,
        )
