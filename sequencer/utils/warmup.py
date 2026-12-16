from __future__ import annotations

"""Warm-up and environment verification helpers."""

from typing import Optional


def verify_dependencies(spacy_model: str = "en_core_web_sm") -> dict[str, bool]:
    """Verifies availability of required dependencies."""
    results: dict[str, bool] = {}

    try:
        import spacy  # type: ignore

        results["spacy"] = True
        try:
            spacy.load(spacy_model)
            results["spacy_model"] = True
        except Exception:
            try:
                import sys
                import subprocess

                subprocess.check_call([sys.executable, "-m", "spacy", "download", spacy_model])
                spacy.load(spacy_model)
                results["spacy_model"] = True
            except Exception:
                results["spacy_model"] = False
    except Exception:
        results["spacy"] = False
        results["spacy_model"] = False

    try:
        import nltk  # type: ignore

        results["nltk"] = True
    except Exception:
        results["nltk"] = False

    try:
        import lemminflect  # type: ignore  # noqa: F401

        results["lemminflect"] = True
    except Exception:
        results["lemminflect"] = False

    try:
        import psutil  # type: ignore  # noqa: F401

        results["psutil"] = True
    except Exception:
        results["psutil"] = False

    return results


def warm_up(sample_text: Optional[str] = None) -> None:
    """Performs lightweight warm-up of preprocessing components."""
    try:
        from ..preprocessing.text_preprocessor import TextPreprocessor
        from ..preprocessing.tokenizer import Tokenizer

        text = sample_text or "Warm-up: Jr. in U.S. example 3.14"
        preprocessor = TextPreprocessor()
        cleaned = preprocessor.preprocess(text)

        tokenizer = Tokenizer()
        tokenizer.tokenize(cleaned)
    except Exception:
        # Warm-up is best-effort; do not block app startup.
        return


def warm_up_full(sample_text: Optional[str] = None) -> None:
    """Performs full pipeline warm-up with sample text."""
    import io
    import sys

    try:
        from ..pipeline.pipeline import PipelineConfig, SequencingPipeline

        text = sample_text or "Warm-up: Mr. Jr. in the U.S. scored 3.14 points."
        config = PipelineConfig(
            use_lemmatization=True,
            remove_stop_words=True,
            lowercase=True,
            min_token_length=1,
        )
        print("[Warm-up] Initialising pipeline components...")
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            pipeline = SequencingPipeline(config)
            pipeline.execute([text], document_names=["warmup"], document_filenames=["warmup.txt"])
        finally:
            sys.stdout = old_stdout
        print("[Warm-up] Ready.")
    except Exception:
        return


__all__ = ["verify_dependencies", "warm_up", "warm_up_full"]
