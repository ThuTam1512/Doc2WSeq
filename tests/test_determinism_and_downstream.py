"""Live determinism, configuration variant, and W-PrefixSpan integration tests."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from benchmarks.run_wprefixspan_downstream import (
    compute_seq_supports,
    ensure_compiled,
    export_spmf_fullpos_and_weights,
    find_java_tools,
    parse_pattern_file,
    run_java_wprefixspan,
    sha256_file,
)
from sequencer.core.application import run_pipeline_from_paths
from sequencer.pipeline.pipeline import PipelineConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_INPUT = REPO_ROOT / "data" / "Input"


class TestDeterminismAndDownstream(unittest.TestCase):
    def test_live_pipeline_determinism(self) -> None:
        cfg = PipelineConfig(
            stopword_source="custom",
            lemmatizer_type="lemminflect-ptb",
            spacy_model="en_core_web_sm",
            emit_tfidf_original=True,
        )
        det_files = (
            "token_sequences.txt",
            "token_sequences.csv",
            "token_sequences.json",
            "token_id_sequences.txt",
            "bow_vectors.txt",
            "tfidf_vectors.txt",
            "tfidf_tokens_full.txt",
        )
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            d1, d2 = pathlib.Path(tmp1), pathlib.Path(tmp2)
            run_pipeline_from_paths(DATA_INPUT, d1, cfg)
            run_pipeline_from_paths(DATA_INPUT, d2, cfg)
            for fn in det_files:
                self.assertEqual(sha256_file(d1 / fn), sha256_file(d2 / fn), f"Mismatch in {fn}")

    def test_spmf_export_and_optional_java_mining(self) -> None:
        cfg = PipelineConfig(
            stopword_source="custom",
            lemmatizer_type="lemminflect-ptb",
            spacy_model="en_core_web_sm",
            emit_tfidf_original=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            run_pipeline_from_paths(DATA_INPUT, out_dir, cfg)
            db_path = out_dir / "db_fullpos.txt"
            w_path = out_dir / "w_L2_txt_mean.txt"
            unw_path = out_dir / "w_unweighted.txt"
            id_to_tok, stats = export_spmf_fullpos_and_weights(
                out_dir / "documents_payload.json", db_path, w_path, unw_path
            )
            self.assertEqual(stats["non_empty_docs"], 2)
            self.assertEqual(stats["total_positions"], 112)
            self.assertEqual(stats["active_vocab"], 86)
            self.assertTrue(db_path.exists() and w_path.exists() and unw_path.exists())

            java_exe, javac_exe = find_java_tools()
            if java_exe and javac_exe:
                ensure_compiled(javac_exe)
                tiny_db = out_dir / "tiny_db.txt"
                tiny_w = out_dir / "tiny_w.txt"
                tiny_db.write_text("1 -1 2 -1 3 -1 -2\n1 -1 2 -1 -2\n2 -1 3 -1 -2\n", encoding="utf-8")
                tiny_w.write_text("1 0.80000000\n2 0.60000000\n3 0.20000000\n", encoding="utf-8")
                pat_out = out_dir / "patterns.txt"
                jinfo = run_java_wprefixspan(java_exe, tiny_db, tiny_w, pat_out, min_ws=0.5, threads=1)
                self.assertGreater(jinfo["java_patterns"], 0)
                pinfo = parse_pattern_file(pat_out, {1: "alpha", 2: "beta", 3: "gamma"})
                self.assertTrue(len(pinfo["top_len2"]) >= 1)
                enriched = compute_seq_supports(tiny_db, pinfo["top_len2"])
                self.assertGreaterEqual(enriched[0]["support"], 1)


if __name__ == "__main__":
    unittest.main()
