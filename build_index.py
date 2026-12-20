"""Build retrieval artifacts for MedRAG from data/processed/chunks_v2.jsonl.

Usage:
    python build_index.py [--project-dir PATH]

Writes (row i of every artifact = line i of chunks_v2.jsonl):
    models/embeddings_v2.npy    normalized sentence embeddings (float32)
    models/bm25_tokens_v2.json  BM25 token lists
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from medrag import EMBEDDING_MODEL_NAME, tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    project = Path(args.project_dir)
    models = project / "models"
    models.mkdir(parents=True, exist_ok=True)

    with (project / "data" / "processed" / "chunks_v2.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    texts = [c["text"] for c in chunks]

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")
    np.save(models / "embeddings_v2.npy", embeddings)

    with (models / "bm25_tokens_v2.json").open("w", encoding="utf-8") as f:
        json.dump([tokenize(t) for t in texts], f)

    assert embeddings.shape[0] == len(chunks)
    print("Chunks:", len(chunks))
    print("Embeddings:", embeddings.shape, embeddings.dtype)
    print("Saved to:", models)


if __name__ == "__main__":
    main()
