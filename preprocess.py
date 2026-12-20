"""MedRAG preprocessing: PDF -> page text -> token-aware chunks.

Usage:
    python preprocess.py [--project-dir PATH]

Reads the guideline PDFs in data/raw/, writes:
    data/processed/all_pages_v2.jsonl   one record per PDF page
    data/processed/chunks_v2.jsonl      retrieval chunks with source metadata
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pymupdf
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Source documents. File names must match the PDFs placed in data/raw/.
SOURCES = [
    {
        "file": "Bookshelf_NBK588130.pdf",
        "document": "WHO Malaria Guidelines 2025",
        "domain": "malaria",
    },
    {
        "file": (
            "Heidenreich-et-al_2022_AHA-ACC-HFSA-Guideline-for-the-Management-of-"
            "Heart-Failure-A-Report-of-the-American-College-of-Cardiology-"
            "American-Heart-Association-Joint-Committee-on-Clinical-Practice-"
            "Guidelines.pdf"
        ),
        "document": "AHA ACC HF Guidelines 2022",
        "domain": "heart_failure",
    },
]

# Pages excluded on purpose after manual inspection (administrative content only).
EXCLUDED_PAGES = {
    ("malaria", 2): "PDF generation info, contact, funding and copyright notice",
    ("heart_failure", 93): "Association staff list and article information",
}

CHUNK_SIZE = 700          # tokens (cl100k_base)
CHUNK_OVERLAP = 100       # tokens
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def extract_pages(raw_dir):
    pages = []
    for src in SOURCES:
        path = raw_dir / src["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing source PDF: {path}")
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                pages.append({
                    "document": src["document"],
                    "domain": src["domain"],
                    "pdf_page": number,
                    "text": page.get_text(),
                })
    return pages


def chunk_pages(pages):
    encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text):
        return len(encoding.encode(text))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_tokens,
        separators=SEPARATORS,
    )
    chunks = []
    for page in pages:
        text = page["text"].strip()
        if not text or (page["domain"], page["pdf_page"]) in EXCLUDED_PAGES:
            continue
        for i, chunk_text in enumerate(splitter.split_text(text)):
            chunks.append({
                "chunk_id": f"{page['domain']}_{page['pdf_page']}_{i}",
                "document": page["document"],
                "domain": page["domain"],
                "pdf_page": page["pdf_page"],
                "chunk_index": i,
                "text": chunk_text,
                "token_count": count_tokens(chunk_text),
            })
    return chunks


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    project = Path(args.project_dir)
    processed = project / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    pages = extract_pages(project / "data" / "raw")
    chunks = chunk_pages(pages)

    # Every non-empty, non-excluded page must have at least one chunk.
    covered = {(c["domain"], c["pdf_page"]) for c in chunks}
    uncovered = [
        (p["domain"], p["pdf_page"]) for p in pages
        if p["text"].strip()
        and (p["domain"], p["pdf_page"]) not in EXCLUDED_PAGES
        and (p["domain"], p["pdf_page"]) not in covered
    ]
    if uncovered:
        raise RuntimeError(f"Pages with text but no chunks: {uncovered}")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise RuntimeError("Duplicate chunk_ids")

    write_jsonl(processed / "all_pages_v2.jsonl", pages)
    write_jsonl(processed / "chunks_v2.jsonl", chunks)

    tokens = [c["token_count"] for c in chunks]
    print("Pages extracted:", len(pages))
    print("Empty pages:", [(p["domain"], p["pdf_page"]) for p in pages if not p["text"].strip()])
    print("Excluded pages:", sorted(EXCLUDED_PAGES))
    print("Chunks:", len(chunks), dict(Counter(c["domain"] for c in chunks)))
    print("Token range:", min(tokens), "to", max(tokens))


if __name__ == "__main__":
    main()
