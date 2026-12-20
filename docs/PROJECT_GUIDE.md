# MedRAG: the whole project, explained from scratch

This guide explains every part of MedRAG in plain words: what each piece does, why it's there, and what the numbers mean.

---

## 1. The problem

Clinical guidelines are long. The WHO malaria guideline is 478 pages and the heart-failure guideline is 138. A doctor or student who wants one answer, like "which beta blockers are recommended in HFrEF?", has to search through hundreds of pages.

A general chatbot can answer from memory, but it may be out of date, mix up sources or invent a dose. In medicine that's dangerous.

**MedRAG's idea:** find the exact guideline passages first, then let the language model answer using only those passages, and show the page they came from so a human can check.

This pattern is called **RAG: Retrieval-Augmented Generation**.

- **Retrieval:** find the relevant text.
- **Augmented:** add that text to the model's prompt.
- **Generation:** the model writes the answer from it.

---

## 2. The pipeline, step by step

### Step 1: Read the PDFs (`preprocess.py`)

PyMuPDF opens each PDF and pulls out the text of every page. Each page becomes a record:

```json
{"document": "WHO Malaria Guidelines 2025", "domain": "malaria", "pdf_page": 154, "text": "..."}
```

Keeping the page number is what makes citations possible later.

Page 1 of the WHO PDF is an image with no text, so it's skipped. Two pages are excluded on purpose because they're administrative (malaria page 2: copyright and contact details; heart-failure page 93: staff list and article information). They're listed in `EXCLUDED_PAGES` with the reason, so the decision is visible, not hidden.

### Step 2: Split pages into chunks

A page can be too long to compare well with a short question, so each page is split into **chunks** of at most **700 tokens** with **100 tokens of overlap**.

- **Token:** a piece of a word, counted with OpenAI's `cl100k_base` tokenizer (from the `tiktoken` library). Roughly 1 token is 3 to 4 characters of English.
- **Why overlap?** If a sentence is cut at a chunk border, the overlap means the next chunk still contains it, so nothing is lost at the edges.
- **How it splits:** `RecursiveCharacterTextSplitter` tries to cut at paragraph breaks first, then line breaks, then sentence ends, then spaces. It only cuts mid-word as a last resort.
- **Why per page?** Each chunk then belongs to exactly one page, so every citation points to one page.

Result: **1,382 chunks** (914 malaria, 468 heart failure). Each has an ID like `heart_failure_37_1` (domain, page, chunk number on that page).

### Step 3: Build the search indexes (`build_index.py`)

Two different kinds of search are built, because each one is good at something the other misses.

**a) Semantic search (embeddings).** The model `all-MiniLM-L6-v2` turns each chunk into a list of 384 numbers, called a **vector** or **embedding**. Texts with similar meaning get similar vectors, even if they use different words. For example, "heart pumping weakly" lands near "reduced ejection fraction".

The vectors are **normalized** (length 1), so the dot product of two vectors equals their **cosine similarity**: 1 means same direction (very similar), 0 means unrelated.

All 1,382 vectors are saved as one matrix in `embeddings_v2.npy` (1,382 rows × 384 columns). **Row i always belongs to chunk i**. If you ever reorder the chunks, you must rebuild the matrix.

**b) Keyword search (BM25).** BM25 scores a chunk higher when it contains the question's words, especially rare words. "Hyperparasitaemia" appears in few chunks, so a match on it counts for a lot. "The" appears everywhere and counts for almost nothing. BM25 also stops a word from counting more and more just because it's repeated, and it adjusts for chunk length.

Each chunk is lowercased and split into words (`tokenize()` in `medrag.py`), and the word lists are saved in `bm25_tokens_v2.json`.

**Why both?** Embeddings understand meaning but can miss exact terms like drug names or abbreviations ("HFrEF", "TEER"). BM25 catches exact terms but doesn't understand synonyms. Together they cover each other's gaps. This is **hybrid retrieval**.

### Step 4: Detect the domain (`detect_domain()` in `medrag.py`)

Before searching, MedRAG decides whether the question is about malaria or heart failure. Each domain has four short descriptions. The question's embedding is compared to them, and the average of the top two similarities becomes that domain's score.

- If the best score is below **0.25**, or the two domains are within **0.025** of each other, MedRAG says the domain is unclear instead of guessing.
- Example: "bacterial pneumonia" scored 0.247 for malaria, just under the threshold, so it was correctly treated as out of scope.

This is a **heuristic**, not a trained classifier, and the scores are similarities, not probabilities.

### Step 5: Retrieve and fuse (`retrieve_by_domain()`)

1. Keep only chunks from the detected domain.
2. Take the top 10 chunks by semantic score, and the top 10 by BM25 score (`candidate_k=10`).
3. Merge the two lists with **Reciprocal Rank Fusion (RRF)**:

   `RRF score = Σ 1 / (60 + rank)`

   A chunk ranked 1st in one list gets 1/61; ranked 1st in both gets 2/61. A chunk in only one list still counts, just less.

**Why RRF instead of adding the raw scores?** Cosine scores sit between about 0 and 1, while BM25 scores can be 5, 20 or 40. They aren't on the same scale, so adding them would let BM25 dominate. RRF only uses the **rank**, so the scales never matter. The constant 60 (from the original RRF paper) keeps the top few ranks from overwhelming everything else.

### Step 6: Rerank (CrossEncoder)

The fused candidates (at most 20, usually fewer because of overlap) go to a **cross-encoder**, `ms-marco-MiniLM-L-6-v2`. It reads the question and a chunk **together** and outputs a relevance score. The top 5 chunks are kept.

**Bi-encoder vs cross-encoder:**

- The embedding model is a **bi-encoder**: it encodes the question and each chunk separately. Chunk vectors can be computed once in advance, so search is fast, but the model never sees the question and chunk side by side.
- The **cross-encoder** sees both at once, so it judges relevance much more precisely, but it must run once per pair at question time. That's slow, which is why it only reranks a short list.

With `candidate_k=30` the reranking was too slow on Colab's CPU, so it's 10.

### Step 7: Generate a grounded answer

The top 5 chunks are put into a prompt with their document name, PDF page and chunk ID. The prompt tells the model to:

- use only these passages, with no outside medical knowledge;
- never invent doses, thresholds or recommendations, and keep units and qualifiers exactly;
- tell formal recommendations apart from supporting text;
- cite document and page for every important claim;
- if the evidence isn't there, reply exactly: *"Insufficient evidence in the retrieved guideline passages to answer this question."* This is called **abstention**.
- remind the reader it's educational, not medical advice.

The answer is generated by a hosted model through the Google Gemini API (model `gemini-3.5-flash-lite`). The API key comes from an environment variable and is never written in the code.

---

## 3. What changed in v2, and why

While checking which pages were indexed, six pages turned out to have no chunks at all. Three of them were real clinical content in the heart-failure guideline:

| Page | Content |
|---|---|
| 42 | Calcium channel blockers (amlodipine, felodipine) and the PRAISE trials |
| 53 | Secondary mitral regurgitation, COAPT and TEER |
| 88 | Palliative and supportive care |

They were already missing in the very first chunk file, so the original cleaning step didn't remove them. The exact cause is unknown because the original preprocessing code wasn't saved.

**v2 fix:** preprocessing was rewritten as a saved script (`preprocess.py`) that rebuilds everything from the PDFs and **refuses to finish** if any page with text has no chunks. The old index stays untouched for comparison.

Interesting result: v2 produces exactly the same 914 malaria chunks and the same token range (22 to 697) as the original, which strongly suggests the original used the same settings and lost those pages for some other reason.

---

## 4. How it was evaluated

There's a set of 13 questions (`evaluation/eval_set.json`), each with the PDF pages where the answer is. Three of them (H6, H7, H8) target the recovered pages. For each question, MedRAG retrieves 5 chunks and checks their pages.

- **Hit@5:** did at least one of the 5 chunks come from a correct page? (1 or 0)
- **Precision@5:** what share of the 5 chunks came from correct pages? 2 out of 5 = 0.4.
- **Recall@5:** what share of the correct pages appeared at all? If 3 of 4 expected pages appeared, 0.75.
- **MRR (Mean Reciprocal Rank):** 1 divided by the position of the first correct chunk. First place = 1.0, second = 0.5, third = 0.33. It rewards putting the right answer at the top.

**Results** (`candidate_k=10`, top 5):

| Index | Questions | Hit@5 | Precision@5 | Recall@5 | MRR |
|---|---|---|---|---|---|
| v1 (original) | original 10 | 1.000 | 0.400 | 0.815 | 0.900 |
| v2 (current) | original 10 | 1.000 | 0.400 | 0.815 | 0.900 |
| v1 (original) | all 13 | 0.769 | 0.308 | 0.627 | 0.692 |
| v2 (current) | all 13 | 1.000 | 0.354 | 0.858 | 0.846 |

v2 scores the same as v1 on the original 10 questions and finds the right page for all 3 questions on the recovered pages (H6 page 42, H7 page 53, H8 page 88), where v1 found none.

So the fix recovered the missing evidence without making anything else worse.

**What these numbers don't prove.** They measure whether the right pages were *retrieved*, on a small hand-made set. They don't measure whether the *answer* is faithful or clinically correct, and the expected-page lists may miss other valid pages. Low precision is partly expected: many questions have only one correct page, so even a perfect result can't fill 5 slots with it.

---

## 5. Honest limitations

- Only two guidelines; domain detection is a similarity heuristic.
- Chunks follow page boundaries, so a recommendation that continues onto the next page is split.
- Tables are read as plain text and can lose their structure.
- Prompt rules reduce made-up content but can't guarantee there is none.
- No clinical validation. It's an educational tool.

---

## 6. Glossary

- **Chunk:** a small piece of a page used for search.
- **Embedding / vector:** numbers that represent meaning.
- **Cosine similarity:** how close two vectors point; 1 = same meaning direction.
- **BM25:** a keyword ranking formula that rewards rare matching words.
- **RRF:** combines ranked lists using only positions.
- **Bi-encoder:** encodes question and text separately; fast.
- **Cross-encoder:** reads question and text together; accurate but slow.
- **Grounding:** making the answer rely only on supplied evidence.
- **Abstention:** refusing to answer when evidence is missing.
- **Hit@k, Precision@k, Recall@k, MRR:** retrieval metrics (see section 4).
