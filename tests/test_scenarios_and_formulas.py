"""Live unit & integration tests verifying Doc2WSeq Scenarios 1 & 2, encoding, and TF-IDF L2 formulas."""

from __future__ import annotations

import json
import math
import pathlib
import re
import tempfile
import unittest

from sequencer.core.application import run_pipeline_from_paths
from sequencer.pipeline.pipeline import PipelineConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_INPUT = REPO_ROOT / "data" / "Input"


def _parse_vectors(path: pathlib.Path) -> dict[str, dict[str, tuple[float, float, float, float]]]:
    out: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        label, rest = line.split("\t", 1)
        out[label] = {}
        for m in re.finditer(
            r"<([^:>]+):TF=([0-9.]+)\|IDF=([0-9.]+)\|TFIDF_RAW=([0-9.]+)\|TFIDF_L2=([0-9.]+)>",
            rest,
        ):
            out[label][m.group(1)] = tuple(float(m.group(i)) for i in range(2, 6))
    return out


class TestScenariosAndFormulas(unittest.TestCase):
    def test_scenario1_doc1_live_pipeline(self) -> None:
        cfg = PipelineConfig(
            stopword_source="custom",
            lemmatizer_type="lemminflect-ptb",
            spacy_model="en_core_web_sm",
            emit_tfidf_original=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            run_pipeline_from_paths(DATA_INPUT / "A", out_dir, cfg)
            manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["corpus"]["documents"], 1)
            self.assertEqual(manifest["corpus"]["vocabulary_size"], 48)  # 46 active + <PAD>, <UNK>
            self.assertEqual(manifest["corpus"]["bow_features"], 46)
            self.assertEqual(manifest["corpus"]["tfidf_features"], 46)

            seq = (out_dir / "token_sequences.txt").read_text(encoding="utf-8").split("\t")[1].split()
            self.assertEqual(len(seq), 52)
            self.assertEqual(len(set(seq)), 46)

            ids = [int(x) for x in (out_dir / "token_id_sequences.txt").read_text(encoding="utf-8").split("\t")[1].split()]
            self.assertEqual(len(ids), 52)
            self.assertEqual(ids[0], 2)  # 'commuter' assigned ID 2 after <PAD>=0, <UNK>=1
            self.assertEqual(ids[2], 4)  # repeated 'traffic' at 1-based position 3 (0-based idx 2)
            self.assertEqual(ids.count(4), 3)

            vecs = next(iter(_parse_vectors(out_dir / "tfidf_vectors.txt").values()))
            self.assertEqual(vecs["commuter"], (0.019231, 0.69897, 0.013442, 0.121268))
            self.assertEqual(vecs["traffic"], (0.057692, 0.69897, 0.040325, 0.363803))

            payload = json.loads((out_dir / "documents_payload.json").read_text(encoding="utf-8"))
            raw_sq_sum = sum(float(x["tfidf"]) ** 2 for x in payload["documents"][0]["tfidf"])
            # Rounded JSON payload values (6 dp) sum to ||x_1||_2 ≈ 0.110843 (5 dp exact)
            self.assertAlmostEqual(math.sqrt(raw_sq_sum), 0.110843, places=5)

            expected_files = {
                "token_sequences.txt",
                "token_sequences.csv",
                "token_sequences.json",
                "token_id_sequences.txt",
                "bow_vectors.txt",
                "tfidf_vectors.txt",
                "tfidf_tokens_full.txt",
                "documents_payload.json",
                "run_manifest.json",
            }
            self.assertTrue(expected_files.issubset({p.name for p in out_dir.iterdir()}))

    def test_scenario2_corpus_mode_live_pipeline(self) -> None:
        cfg = PipelineConfig(
            stopword_source="custom",
            lemmatizer_type="lemminflect-ptb",
            spacy_model="en_core_web_sm",
            emit_tfidf_original=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            run_pipeline_from_paths(DATA_INPUT, out_dir, cfg)
            manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["corpus"]["documents"], 2)
            self.assertEqual(manifest["corpus"]["vocabulary_size"], 88)  # 86 active + 2 special
            self.assertEqual(manifest["corpus"]["tfidf_features"], 86)

            vecs = _parse_vectors(out_dir / "tfidf_vectors.txt")
            self.assertAlmostEqual(vecs["A"]["internet"][3], 0.312551, places=6)
            self.assertAlmostEqual(vecs["A"]["traffic"][3], 0.379352, places=6)
            self.assertAlmostEqual(vecs["B"]["internet"][3], 0.426258, places=6)
            self.assertAlmostEqual(vecs["B"]["mae"][3], 0.310417, places=6)


if __name__ == "__main__":
    unittest.main()
