"""Download and parse BEIR datasets (corpus, queries, qrels)."""

import csv
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class BeirDataset:
    corpus: dict[str, Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance}

    @property
    def eval_queries(self) -> dict[str, str]:
        """Only the queries that have relevance judgements for this split."""
        return {qid: q for qid, q in self.queries.items() if qid in self.qrels}


def download(name: str, data_dir: Path) -> Path:
    """Download and unzip a BEIR dataset if it isn't already on disk."""
    target = data_dir / name
    if (target / "corpus.jsonl").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    urllib.request.urlretrieve(BEIR_URL.format(name=name), zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    zip_path.unlink()
    return target


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: Path) -> dict[str, Document]:
    return {
        row["_id"]: Document(doc_id=row["_id"], title=row.get("title", ""), text=row["text"])
        for row in _read_jsonl(path / "corpus.jsonl")
    }


def load_queries(path: Path) -> dict[str, str]:
    return {row["_id"]: row["text"] for row in _read_jsonl(path / "queries.jsonl")}


def load_qrels(path: Path, split: str = "test") -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            score = int(row["score"])
            if score > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = score
    return qrels


def load_dataset(name: str, data_dir: Path, split: str = "test") -> BeirDataset:
    path = download(name, data_dir)
    return BeirDataset(
        corpus=load_corpus(path),
        queries=load_queries(path),
        qrels=load_qrels(path, split),
    )
