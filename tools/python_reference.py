"""Generate the pinned BM25S fixture, or check a Rust quickstart index in Python.

uv run --python 3.12.3 --with-requirements tools/requirements-reference.txt \
    python -I tools/python_reference.py

The four documents come from the quickstart in xhluca/bm25s 0.3.17.
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform

import bm25s
import numpy as np


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
BM25S_VERSION = "0.3.17"
NUMPY_VERSION = "1.26.4"
TOKENIZER = {
    "lower": True,
    "token_pattern": r"(?u)\b\w\w+\b",
    "stopwords": "english",
    "stemmer": None,
    "allow_empty": True,
    "show_progress": False,
}
MODEL = {
    "method": "lucene",
    "idf_method": "lucene",
    "k1": 1.5,
    "b": 0.75,
    "delta": 0.5,
    "dtype": "float32",
    "int_dtype": "int32",
    "backend": "numpy",
    "csc_backend": "numpy",
}
ATOL = 1e-6
RTOL = 1e-5


def quickstart_documents():
    corpus = (FIXTURES / "quickstart.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in corpus.splitlines()]


def snapshot(name, documents, queries):
    texts = [doc if isinstance(doc, str) else doc["text"] for doc in documents]
    token_ids = bm25s.tokenize(texts, **TOKENIZER)
    document_tokens = bm25s.tokenization.convert_tokenized_to_string_list(token_ids)
    model = bm25s.BM25(**MODEL)
    model.index(token_ids, show_progress=False)

    examples = []
    for label, query, k in queries:
        tokens = bm25s.tokenize(query, return_ids=False, **TOKENIZER)[0]
        # The ID API also yields a dense zero vector for an empty query.
        scores = model.get_scores_from_ids(model.get_tokens_ids(tokens))
        example = {
            "name": label,
            "query": query,
            "k": k,
            "tokens": tokens,
            "scores": scores.tolist(),
        }
        try:
            result = model.retrieve(
                [tokens], k=k, backend_selection="numpy", show_progress=False
            )
        except ValueError as error:
            example["python_error"] = str(error)
        else:
            ordered = sorted(range(len(scores)), key=lambda doc_id: (-scores[doc_id], doc_id))
            example["normalized_ids"] = ordered[:k]
            example["numpy_ids"] = result.documents[0].tolist()
        examples.append(example)

    fixture = {
        "name": name,
        "documents": documents,
        "document_tokens": document_tokens,
        "vocabulary": model.vocab_dict,
        "queries": examples,
    }
    return fixture, model


def reference():
    quickstart, quickstart_model = snapshot(
        "quickstart",
        quickstart_documents(),
        [
            ("readme", "does the fish purr like a cat?", 2),
            ("repeated", "fish fish purr", 2),
            ("mixed unknown", "fish unknownword", 2),
            ("all unknown and tied", "unknownword", 2),
            ("empty", "", 2),
            ("only stopwords", "THE and this", 2),
            ("zero k", "fish", 0),
            ("negative k", "fish", -1),
            ("k too large", "fish", 5),
            ("full corpus", "fish", 4),
        ],
    )
    unicode, _ = snapshot(
        "unicode and metadata",
        [
            {"id": "vn-1", "text": "CÀ PHÊ ở Huế, 東京! CAFE_42", "meta": {"language": "vi"}},
            {"id": "vn-2", "text": "Cà phê ở Huế, 東京! cafe_42", "tags": ["cà phê"]},
            {"id": "vn-3", "text": "Việt Nam có cà phê và e\u0301clair."},
        ],
        [
            ("positive tie at cutoff", "HUẾ CAFE_42 東京", 1),
            ("numbers and accents", "cà phê 42 éclair", 3),
        ],
    )
    return {
        "python": platform.python_version(),
        "bm25s": BM25S_VERSION,
        "numpy": NUMPY_VERSION,
        "tokenizer": TOKENIZER,
        "model": MODEL,
        "selection_backend": "numpy",
        "atol": ATOL,
        "rtol": RTOL,
        "cases": [quickstart, unicode],
    }, quickstart_model


def verify_saved_index(path, expected, reference_model, *, mmap):
    model = bm25s.BM25.load(path, mmap=mmap, load_corpus=True, show_progress=False)
    if model.vocab_dict != expected["vocabulary"]:
        raise AssertionError("reopened index has a different vocabulary")
    documents = [{"id": i, "text": doc} for i, doc in enumerate(expected["documents"])]
    if list(model.corpus) != documents:
        raise AssertionError("reopened index has different corpus rows")

    for array in ("indptr", "indices", "data"):
        actual = model.scores[array]
        wanted = reference_model.scores[array]
        if actual.dtype != wanted.dtype:
            raise AssertionError(f"{array} dtype is {actual.dtype}, expected {wanted.dtype}")
        if array == "data":
            np.testing.assert_allclose(actual, wanted, atol=ATOL, rtol=RTOL)
        else:
            np.testing.assert_array_equal(actual, wanted)

    for query in expected["queries"]:
        query_ids = model.get_tokens_ids(query["tokens"])
        np.testing.assert_allclose(
            model.get_scores_from_ids(query_ids), query["scores"], atol=ATOL, rtol=RTOL
        )
        if "numpy_ids" in query:
            result = model.retrieve(
                [query["tokens"]], k=query["k"], backend_selection="numpy", show_progress=False
            )
            expected_docs = [documents[i] for i in query["numpy_ids"]]
            if result.documents[0].tolist() != expected_docs:
                raise AssertionError(f"reopened index ranked {query['name']} differently")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIXTURES / "python")
    parser.add_argument("--verify-rust-index", type=Path)
    args = parser.parse_args()

    versions = (importlib.metadata.version("bm25s"), np.__version__)
    if versions != (BM25S_VERSION, NUMPY_VERSION):
        parser.error(f"expected BM25S {BM25S_VERSION} and NumPy {NUMPY_VERSION}, got {versions}")

    fixtures, model = reference()
    quickstart = fixtures["cases"][0]
    if args.verify_rust_index:
        for mmap in (False, True):
            verify_saved_index(args.verify_rust_index, quickstart, model, mmap=mmap)
            print(f"BM25S reopened and verified {args.verify_rust_index} (mmap={mmap})")
        return

    index_path = args.output / "index"
    model.save(index_path, corpus=quickstart["documents"], show_progress=False)
    (args.output / "reference.json").write_text(
        json.dumps(fixtures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote Python reference data to {args.output}")


if __name__ == "__main__":
    main()
