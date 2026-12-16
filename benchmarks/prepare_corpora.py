"""Portable downloader/builder for the 7 public benchmark corpora used in Section 3.5.1."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "tmp" / "datasets"


def save_docs(data_dir: Path, name: str, docs: List[str], limit_tokens: int = 15000, max_docs: int = 300) -> dict:
    """Deterministically selects clean non-empty docs up to token/doc budget and saves JSON."""
    data_dir.mkdir(parents=True, exist_ok=True)
    selected: List[str] = []
    total_words = 0
    for d in docs:
        cleaned = " ".join(str(d).split())
        if not cleaned:
            continue
        w = len(cleaned.split())
        if w < 5:
            continue
        selected.append(cleaned)
        total_words += w
        if len(selected) >= max_docs or total_words >= limit_tokens:
            break

    out_path = data_dir / f"{name}.json"
    out_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dataset": name, "docs": len(selected), "approx_words": total_words, "path": str(out_path)}


def prepare_ag_news(data_dir: Path) -> dict:
    csv_path = data_dir / "ag_news_test.csv"
    if not csv_path.exists():
        url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"
        urllib.request.urlretrieve(url, csv_path)
    docs: List[str] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) >= 3:
                docs.append(f"{row[1]}. {row[2]}")
    return save_docs(data_dir, "ag_news", docs)


def prepare_reuters(data_dir: Path) -> dict:
    import nltk

    nltk_dir = data_dir / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(nltk_dir))
    try:
        from nltk.corpus import reuters
        _ = reuters.fileids()
    except LookupError:
        nltk.download("reuters", download_dir=str(nltk_dir), quiet=True)
        from nltk.corpus import reuters

    test_ids = sorted(fid for fid in reuters.fileids() if fid.startswith("test/"))
    docs = [reuters.raw(fid) for fid in test_ids]
    return save_docs(data_dir, "reuters_21578", docs)


def prepare_20newsgroups(data_dir: Path) -> dict:
    from sklearn.datasets import fetch_20newsgroups

    ds = fetch_20newsgroups(
        subset="test",
        data_home=str(data_dir / "sklearn_data"),
        remove=("headers", "footers", "quotes"),
    )
    return save_docs(data_dir, "20_newsgroups", list(ds.data))


def prepare_cranfield(data_dir: Path) -> dict:
    xml_path = data_dir / "cran.all.1400.xml"
    if not xml_path.exists():
        for branch in ("main", "master"):
            url = f"https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/{branch}/cran.all.1400.xml"
            try:
                urllib.request.urlretrieve(url, xml_path)
                break
            except Exception:
                continue
    raw_xml = xml_path.read_text(encoding="utf-8", errors="ignore")
    root = ET.fromstring(f"<root>{raw_xml}</root>")
    docs: List[str] = []
    for doc_el in root.findall(".//doc"):
        title = (doc_el.findtext("title") or "").strip()
        text = (doc_el.findtext("text") or "").strip()
        docs.append(f"{title}. {text}".strip(". "))
    return save_docs(data_dir, "cranfield", docs)


def prepare_beir(data_dir: Path, name: str) -> dict:
    zip_path = data_dir / f"{name}.zip"
    corpus_jsonl = data_dir / name / "corpus.jsonl"
    if not corpus_jsonl.exists():
        if not zip_path.exists():
            url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
    docs: List[str] = []
    with corpus_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            title = (obj.get("title") or "").strip()
            text = (obj.get("text") or "").strip()
            docs.append(f"{title}. {text}" if title else text)
    return save_docs(data_dir, name, docs)


def prepare_pubmed_rct(data_dir: Path) -> dict:
    txt_path = data_dir / "pubmed_200k_rct_test.txt"
    if not txt_path.exists():
        url = "https://raw.githubusercontent.com/Franck-Dernoncourt/pubmed-rct/master/PubMed_200k_RCT/test.txt"
        urllib.request.urlretrieve(url, txt_path)
    docs: List[str] = []
    cur: List[str] = []
    with txt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("###"):
                if cur:
                    docs.append(" ".join(cur))
                    cur = []
                continue
            parts = s.split("\t", 1)
            cur.append(parts[1] if len(parts) == 2 else s)
    if cur:
        docs.append(" ".join(cur))
    return save_docs(data_dir, "pubmed_200k_rct", docs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare standardized JSON slices for the 7 public corpora.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    stats = [
        prepare_ag_news(args.data_dir),
        prepare_reuters(args.data_dir),
        prepare_20newsgroups(args.data_dir),
        prepare_cranfield(args.data_dir),
        prepare_beir(args.data_dir, "nfcorpus"),
        prepare_beir(args.data_dir, "scifact"),
        prepare_pubmed_rct(args.data_dir),
    ]
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
