"""Build the small milestone-5 reference and optionally verify the Rust CLI.

uv run --python 3.12.3 --with-requirements tools/requirements-reference.txt \
    --with PyStemmer==2.2.0.3 python tools/python_extended_reference.py
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import tempfile

import bm25s
import numpy as np
import Stemmer

from python_reference import ATOL, BM25S_VERSION, FIXTURES, MODEL, NUMPY_VERSION, RTOL, TOKENIZER


DOCUMENTS = [
    {"row": "cat", "text": "A cat shared a room and likes to purr purr."},
    {"row": "dog", "text": "The dog shared the best news and likes to play."},
    {"row": "bird", "text": "The bird shared a cage and can fly."},
    {"row": "fish", "text": "The fish shared water with a cat and swims."},
    {"row": "blank", "text": "the a"},
]
QUERIES = ["fish swims fish", "cat shared purr", "fly shared", "nonexistentword", "", "the an"]
WEIGHTS = np.array([0.0, 0.4, -0.25, 1.5, 1.1], dtype=np.float32)
METHODS = [
    {"method": method, "idf_method": method}
    for method in ("lucene", "robertson", "atire", "bm25l", "bm25+")
] + [
    {"method": "bm25l", "idf_method": "atire", "k1": 0.9, "b": 0.4, "delta": 0.2},
    {"method": "bm25+", "idf_method": "robertson", "k1": 2.1, "b": 0.6, "delta": 1.2},
]
TOKEN_CASES = [
    ({"stemmer": "english"}, ["RUNNING runners studies studied; skies are generous", "the and"]),
    ({"stemmer": "french", "stopwords": "fr"}, ["Les chats mangeraient les pommes", "être et avoir"]),
    ({"stemmer": "german", "stopwords": "german"}, ["Die Katzen spielen und Häuser sind schön"]),
    ({"stopwords": "english_plus"}, ["Something about yourself and all those cats"]),
    ({"lower": False, "stopwords": ["keep"], "pattern": "[A-Za-z0-9]+"}, ["RED keep Keep a x3"]),
    ({"lower": False, "stopwords": None, "pattern": "#([a-z]+)"}, ["one #rust two #python #Élan"]),
    ({"stopwords": None, "allow_empty": False}, ["!?", "東京 Việt Café e\u0301clair"]),
]
STOPWORD_LANGUAGES = (
    "english", "english_plus", "german", "dutch", "french", "spanish", "portuguese",
    "italian", "russian", "swedish", "norwegian", "chinese", "turkish", "korean", "danish",
)


def tokenizer_fixture(config, texts):
    options = {**TOKENIZER, **config, "return_ids": False}
    if "pattern" in options:
        options["token_pattern"] = options.pop("pattern")
    if options["stemmer"]:
        options["stemmer"] = Stemmer.Stemmer(options["stemmer"])
    return {"config": config, "texts": texts, "tokens": bm25s.tokenize(texts, **options)}


def scores_for(model, tokens, mask):
    return [model.get_scores_from_ids(model.get_tokens_ids(query), weight_mask=mask) for query in tokens]


def generate():
    texts = [doc["text"] for doc in DOCUMENTS]
    doc_tokens = bm25s.tokenize(texts, **TOKENIZER, return_ids=False)
    query_tokens = bm25s.tokenize(QUERIES, **TOKENIZER, return_ids=False)
    models, cases = [], []
    for settings in METHODS:
        model = bm25s.BM25(**{**MODEL, **settings})
        model.index(bm25s.tokenize(texts, **TOKENIZER), show_progress=False)
        models.append(model)
        scores, weighted = (np.array(scores_for(model, query_tokens, mask)) for mask in (None, WEIGHTS))
        native = model.retrieve(query_tokens, k=3, weight_mask=WEIGHTS, backend_selection="numpy", show_progress=False)
        cases.append({
            "scoring": {key: getattr(model, key) for key in ("method", "idf_method", "k1", "b", "delta")},
            "scores": scores.tolist(), "weighted": weighted.tolist(),
            "top_k": np.argsort(-weighted, axis=1, kind="stable")[:, :3].tolist(),
            "numpy_top_k": native.documents.tolist(),
        })
    return {
        "versions": {"bm25s": BM25S_VERSION, "numpy": NUMPY_VERSION, "pystemmer": version("PyStemmer")},
        "documents": DOCUMENTS, "document_tokens": doc_tokens,
        "queries": QUERIES, "query_tokens": query_tokens, "weights": WEIGHTS.tolist(),
        "atol": ATOL, "rtol": RTOL, "cases": cases,
        "tokenizers": [tokenizer_fixture(config, texts) for config, texts in TOKEN_CASES],
    }, models


def check_cli(cli, result, models, work):
    qpath, weights, cpath = (work / name for name in ("queries.txt", "weights.json", "documents.jsonl"))
    qpath.write_text("\n".join(QUERIES) + "\n", encoding="utf-8")
    weights.write_text(json.dumps(result["weights"]), encoding="utf-8")
    cpath.write_text("\n".join(map(json.dumps, DOCUMENTS)) + "\n", encoding="utf-8")

    for i, (case, python) in enumerate(zip(result["cases"], models, strict=True)):
        rust_index, python_index = work / f"rust-{i}", work / f"python-{i}"
        args = [str(cli), "index", str(cpath), "-o", str(rust_index)]
        for name, value in case["scoring"].items():
            args.extend([f"--{name.replace('_', '-')}", str(value)])
        subprocess.run(args, check=True)
        python.save(python_index, corpus=DOCUMENTS, show_progress=False)

        for mmap in (False, True):
            loaded = bm25s.BM25.load(rust_index, mmap=mmap, load_corpus=True, show_progress=False)
            assert list(loaded.corpus) == DOCUMENTS
            np.testing.assert_allclose(scores_for(loaded, result["query_tokens"], WEIGHTS), case["weighted"], atol=ATOL, rtol=RTOL)
            flags = ["--mmap"] if mmap else []
            for path in (rust_index, python_index):
                args = [str(cli), "search", "-i", str(path), "--queries", str(qpath), "--weight-mask", str(weights), "-k", "3", *flags]
                batch = json.loads(subprocess.check_output(args, text=True))
                assert len(batch) == len(QUERIES)
                for row, scores, expected in zip(batch, case["weighted"], case["top_k"], strict=True):
                    np.testing.assert_allclose([hit["score"] for hit in row], [scores[doc] for doc in expected], atol=ATOL, rtol=RTOL)
                    assert all(hit["document"] == DOCUMENTS[hit["doc_id"]] for hit in row)

    columns = work / "columns.csv"
    columns.write_text('id,body,topic\na,"phrase, one",test\nb,"line\nbreak",two\nc,quiet dog,three\n', encoding="utf-8")
    data = [
        (columns, "body"),
        (work / "data.json", "body"),
        (work / "data.jsonl", "body"),
        (work / "data.txt", None),
    ]
    rows = [{"row": "a", "body": "phrase, one"}, {"row": "b", "body": "line\nbreak"}, {"row": "c", "body": "quiet dog"}]
    data[1][0].write_text(json.dumps(rows), encoding="utf-8")
    data[2][0].write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    data[3][0].write_text("\n  phrase, one  \n\nline break\nquiet dog\n", encoding="utf-8")
    from bm25s.high_level import load

    for i, (path, column) in enumerate(data):
        expected = bm25s.BM25(**MODEL)
        expected.index(bm25s.tokenize(load(path, document_column=column), **TOKENIZER), show_progress=False)
        index = work / f"format-{i}"
        flag = ["--document-column", column] if column else []
        subprocess.run([str(cli), "index", str(path), "-o", str(index), *flag], check=True)
        actual = bm25s.BM25.load(index, show_progress=False)
        query_tokens = [["phrase", "quiet", "break"]]
        np.testing.assert_allclose(scores_for(actual, query_tokens, None), scores_for(expected, query_tokens, None), atol=ATOL, rtol=RTOL)

    config = work / "tokenizer.json"
    config.write_text(json.dumps({"stemmer": "english", "stopwords": None}), encoding="utf-8")
    cpath.write_text('"swimmers swimming"\n"dogs"\n', encoding="utf-8")
    index = work / "tokenizer"
    subprocess.run([str(cli), "index", str(cpath), "-o", str(index), "--tokenizer-config", str(config)], check=True)
    hits = json.loads(subprocess.check_output([str(cli), "search", "-i", str(index), "--mmap", "-k", "1", "swims"], text=True))
    assert hits[0]["doc_id"] == 0 and hits[0]["score"] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIXTURES / "python" / "extended.json")
    parser.add_argument("--rust-cli", type=Path)
    parser.add_argument("--stopwords-output", type=Path)
    args = parser.parse_args()
    if (bm25s.__version__, np.__version__, version("PyStemmer")) != (BM25S_VERSION, NUMPY_VERSION, "2.2.0.3"):
        parser.error("use the pinned reference packages in the command above")
    result, models = generate()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.stopwords_output:
        words = {language: sorted(set(bm25s.tokenization._infer_stopwords(language))) for language in STOPWORD_LANGUAGES}
        args.stopwords_output.write_text(json.dumps(words, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.rust_cli:
        with tempfile.TemporaryDirectory() as directory:
            check_cli(args.rust_cli.resolve(), result, models, Path(directory))
        print("Verified both load modes and directions, weighted CLI batches, all input formats, and tokenizer persistence")
    print(f"Wrote extended reference data to {args.output}")


if __name__ == "__main__":
    main()
