"""Page-level retrieval evaluation for MedRAG.

Usage:
    python evaluate.py [--index v2|v1] [--candidate-k 10] [--top-k 5]

v1 = original artifacts (clean_chunks.jsonl, embeddings.npy, bm25_tokens.json)
v2 = rebuilt artifacts (chunks_v2.jsonl, embeddings_v2.npy, bm25_tokens_v2.json)

Metrics are page-based and preliminary: a retrieved chunk counts as relevant
when its PDF page is in the question's expected_pages list. This measures
retrieval only, not answer correctness or clinical validity.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from medrag import EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME, retrieve_by_domain

INDEXES = {
    "v1": ("data/processed/clean_chunks.jsonl", "models/embeddings.npy", "models/bm25_tokens.json"),
    "v2": ("data/processed/chunks_v2.jsonl", "models/embeddings_v2.npy", "models/bm25_tokens_v2.json"),
}


def load_app(project, index):
    chunks_path, emb_path, bm25_path = (project / p for p in INDEXES[index])
    with chunks_path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    embeddings = np.load(emb_path)
    with bm25_path.open(encoding="utf-8") as f:
        bm25 = BM25Okapi(json.load(f))
    assert embeddings.shape[0] == len(chunks), "embeddings/chunks misaligned"
    return {
        "chunks": chunks,
        "embeddings": embeddings,
        "bm25": bm25,
        "embedding_model": SentenceTransformer(EMBEDDING_MODEL_NAME),
        "reranker": CrossEncoder(RERANKER_MODEL_NAME),
    }


def score(retrieved_pages, expected, k):
    expected = set(expected)
    hits = [p in expected for p in retrieved_pages[:k]]
    first = next((i for i, h in enumerate(hits, start=1) if h), None)
    return {
        "hit": float(any(hits)),
        "precision": sum(hits) / k,
        "recall": len(expected & set(retrieved_pages[:k])) / len(expected),
        "mrr": 1 / first if first else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--index", choices=INDEXES, default="v2")
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    project = Path(args.project_dir)

    dataset = json.loads((project / "evaluation" / "eval_set.json").read_text(encoding="utf-8"))
    app = load_app(project, args.index)

    rows = []
    for item in dataset:
        results = retrieve_by_domain(
            item["question"], item["domain"], app,
            top_k=args.top_k, candidate_k=args.candidate_k,
        )
        pages = [app["chunks"][idx]["pdf_page"] for idx, _ in results]
        rows.append({"id": item["id"], "retrieved_pages": pages,
                     **score(pages, item["expected_pages"], args.top_k)})

    print(f"index={args.index} candidate_k={args.candidate_k} top_k={args.top_k}")
    print(f"{'ID':<4} {'Hit':>4} {'P@k':>5} {'R@k':>5} {'MRR':>5}  pages")
    for r in rows:
        print(f"{r['id']:<4} {r['hit']:>4.0f} {r['precision']:>5.2f} {r['recall']:>5.2f} "
              f"{r['mrr']:>5.2f}  {r['retrieved_pages']}")
    groups = {"original 10": [r for r in rows if r["id"] not in ("H6", "H7", "H8")],
              "all": rows}
    summary = {}
    for name, group in groups.items():
        means = {m: float(np.mean([r[m] for r in group])) for m in ("hit", "precision", "recall", "mrr")}
        summary[name] = means
        print(f"Mean ({name}, n={len(group)}): " +
              "  ".join(f"{m}={v:.3f}" for m, v in means.items()))

    out = project / "evaluation" / f"results_{args.index}.json"
    out.write_text(json.dumps({"settings": vars(args), "rows": rows, "summary": summary}, indent=2))
    print("Saved:", out)


if __name__ == "__main__":
    main()
