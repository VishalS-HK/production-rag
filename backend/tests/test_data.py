import json

from app.data.beir import Document, load_dataset
from app.data.chunking import chunk_documents


def _write_fake_beir(root):
    ds = root / "fake"
    (ds / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Aspirin", "text": "Aspirin reduces fever."},
        {"_id": "d2", "title": "Statins", "text": "Statins lower cholesterol."},
    ]
    (ds / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus))
    queries = [{"_id": "q1", "text": "what lowers cholesterol"}, {"_id": "q2", "text": "unused"}]
    (ds / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in queries))
    (ds / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td2\t1\nq1\td1\t0\n")


def test_load_dataset_parses_files_and_drops_zero_relevance(tmp_path):
    _write_fake_beir(tmp_path)
    ds = load_dataset("fake", tmp_path)
    assert ds.corpus["d1"] == Document("d1", "Aspirin", "Aspirin reduces fever.")
    assert ds.qrels == {"q1": {"d2": 1}}
    assert ds.eval_queries == {"q1": "what lowers cholesterol"}


def test_chunking_keeps_doc_id_and_overlaps():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_documents([Document("d1", "T", text)], chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 1
    assert all(c.doc_id == "d1" and c.title == "T" for c in chunks)
    assert [c.chunk_id for c in chunks[:2]] == ["d1-0", "d1-1"]
    assert chunks[0].text.split()[-1] in chunks[1].text  # overlap


def test_empty_text_falls_back_to_title():
    chunks = chunk_documents([Document("d1", "Only a title", "  ")])
    assert [c.text for c in chunks] == ["Only a title"]
