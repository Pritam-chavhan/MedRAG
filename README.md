<picture><source media="(max-width: 640px)" srcset="docs/banner-phone.svg"><img src="docs/banner.svg" width="100%" alt="MedRAG. 616 pages. It finds the one that answers you. Searches two clinical guidelines, cites the page, or says it doesn't know."></picture>

# MedRAG

MedRAG is a command-line evidence assistant for two clinical practice guidelines. It finds the passages that answer a question, combines keyword and meaning-based search, reranks the results, and writes an answer that uses only those passages and cites the source document and PDF page. When the retrieved passages don't support an answer, it says so.

> **Educational use only.** MedRAG is not a diagnostic tool, does not give personal treatment advice and has not been clinically validated. Always check the original guideline and consult a qualified clinician.

## Guidelines covered

| Domain | Source | PDF pages |
|---|---|---|
| Malaria | WHO Guidelines for Malaria (2025) | 478 |
| Heart failure | 2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure | 138 |

## How it works

<picture><source media="(max-width: 640px)" srcset="docs/architecture-phone.svg"><img src="docs/architecture.svg" width="100%" alt="Two PDFs become page text and 700-token chunks with 100 tokens of overlap. A question gets a domain check, keyword and embedding search, Reciprocal Rank Fusion, and cross-encoder reranking to five passages. Gemini then answers with citations or says the evidence is insufficient."></picture>

The PDFs are split into 700-token chunks with 100 tokens of overlap, so a sentence at a boundary appears in both.

1. **Domain detection:** the question is compared with short descriptions of each guideline. If neither is a clear match, MedRAG reports the domain as unclear instead of guessing.
2. **Hybrid retrieval:** semantic search (`all-MiniLM-L6-v2`, normalized dot product) and BM25 each return their top candidates within the detected domain.
3. **Fusion:** Reciprocal Rank Fusion merges both ranked lists, so the two scoring scales never need to be compared directly.
4. **Reranking:** a cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores each question and passage pair together and keeps the top 5.
5. **Answering:** the language model is instructed to use only the supplied passages, keep doses and qualifiers exactly as written, cite document and page, and reply *"Insufficient evidence in the retrieved guideline passages to answer this question."* when the evidence is missing.

## Project layout

```
MedRAG/
├── medrag.py              # CLI app: retrieval, reranking, answer generation
├── preprocess.py          # PDFs -> page text -> chunks
├── build_index.py         # chunks -> embeddings + BM25 tokens
├── evaluate.py            # page-level retrieval evaluation
├── evaluation/
│   ├── eval_set.json      # 13 questions with expected source pages
│   └── results_v*.json    # written by evaluate.py (not committed)
├── data/raw/              # guideline PDFs (not committed, see below)
├── data/processed/        # generated page text and chunks (not committed)
└── models/                # generated embeddings and BM25 tokens (not committed)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

PyTorch is installed by `sentence-transformers`. On a machine without a GPU you can install the smaller CPU build first from the [PyTorch site](https://pytorch.org/get-started/locally/).

### 2. Get the guideline PDFs

The guideline documents are not included in this repository. Download them from their publishers and save them in `data/raw/` with these file names:

- `Bookshelf_NBK588130.pdf`: WHO Guidelines for Malaria, from the NCBI Bookshelf (NBK588130)
- `Heidenreich-et-al_2022_AHA-ACC-HFSA-Guideline-for-the-Management-of-Heart-Failure-A-Report-of-the-American-College-of-Cardiology-American-Heart-Association-Joint-Committee-on-Clinical-Practice-Guidelines.pdf`: the 2022 AHA/ACC/HFSA heart failure guideline (Heidenreich et al., *Circulation* 2022)

### 3. Build the index

```bash
python preprocess.py     # writes data/processed/chunks_v2.jsonl
python build_index.py    # writes models/embeddings_v2.npy and models/bm25_tokens_v2.json
```

### 4. Add an API key for answer generation

Answer generation calls a hosted language model (see Credits). Set the key as an environment variable, never in code:

```bash
export GEMINI_API_KEY="your-key"
```

In Google Colab, store it in Colab Secrets and load it with `os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")`.

### 5. Run

```bash
python medrag.py
```

By default MedRAG looks for its data next to `medrag.py`. Set `MEDRAG_DIR` to use another folder.

Example questions:

- What is the recommended malaria vaccine schedule?
- Which beta blockers are recommended for patients with HFrEF?
- When are MRAs recommended in patients with HFrEF?

## Evaluation

`python evaluate.py` runs 13 questions (5 malaria, 8 heart failure; 3 of them target pages that v2 added to the index) and reports page-level retrieval metrics at top 5, with `candidate_k=10`.

| Index | Questions | Hit@5 | Precision@5 | Recall@5 | MRR |
|---|---|---|---|---|---|
| v1 (original) | original 10 | 1.000 | 0.400 | 0.815 | 0.900 |
| v2 (current) | original 10 | 1.000 | 0.400 | 0.815 | 0.900 |
| v1 (original) | all 13 | 0.769 | 0.308 | 0.627 | 0.692 |
| v2 (current) | all 13 | 1.000 | 0.354 | 0.858 | 0.846 |

v2 scores the same as v1 on the original 10 questions and finds the right page for all 3 questions on the recovered pages (H6 page 42, H7 page 53, H8 page 88), where v1 found none.

These are preliminary **retrieval** metrics on a small hand-made question set. A chunk counts as relevant when its PDF page is in the expected list, and those lists may not be complete. They don't measure answer faithfulness or clinical accuracy.

## Limitations

- Only two guidelines are indexed, and domain detection is a similarity heuristic, not a calibrated classifier.
- Chunking is per page, so a recommendation that spans a page break can be split.
- Tables and figures are read as plain text, which can lose structure.
- Prompt instructions reduce, but cannot rule out, unsupported statements in generated answers.
- Answer generation needs a network connection and an API key.

## Credits

Designed and built by Pritam Chavhan.

MedRAG builds on these third-party components:

- **Guidelines:** World Health Organization; American Heart Association, American College of Cardiology and Heart Failure Society of America. All guideline content belongs to its publishers.
- **Models:** `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face.
- **Answer generation:** Google Gemini API (`google-genai`).
- **Libraries:** PyMuPDF, tiktoken, LangChain text splitters, rank-bm25, NumPy, sentence-transformers.
