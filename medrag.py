# MedRAG - Medical Guideline Evidence Assistant

import os
import json
import re

import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from google import genai
# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_PATH = os.environ.get(
    "MEDRAG_DIR", os.path.dirname(os.path.abspath(__file__))
)

CHUNKS_PATH = os.path.join(
    PROJECT_PATH, "data/processed/chunks_v2.jsonl"
)

EMBEDDINGS_PATH = os.path.join(
    PROJECT_PATH, "models/embeddings_v2.npy"
)

BM25_PATH = os.path.join(
    PROJECT_PATH, "models/bm25_tokens_v2.json"
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

GENERATION_MODEL = "gemini-3.5-flash-lite"

# ==========================================
# 2. TOKENIZATION
# ==========================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

# ==========================================
# 3. DATA LOADING
# ==========================================

def load_chunks():
    chunks = []

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    return chunks

def load_embeddings():
    return np.load(EMBEDDINGS_PATH)

def load_bm25():
    with open(BM25_PATH, "r", encoding="utf-8") as file:
        tokenized_chunks = json.load(file)

    return BM25Okapi(tokenized_chunks)

# ==========================================
# 4. MODEL INITIALIZATION
# ==========================================

def load_models():

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    reranker = CrossEncoder(
        RERANKER_MODEL_NAME
    )

    return embedding_model, reranker

# ==========================================
# 5. ANSWER GENERATION CLIENT
# ==========================================

def load_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is missing.")

    return genai.Client(api_key=api_key)
def initialize():

    print("Loading MedRAG components...\n")

    chunks = load_chunks()
    print(f"Loaded chunks: {len(chunks)}")

    embeddings = load_embeddings()
    print(f"Loaded embeddings: {embeddings.shape}")

    bm25 = load_bm25()
    print("BM25 index rebuilt.")

    embedding_model, reranker = load_models()
    print("Embedding model loaded.")
    print("Cross-Encoder loaded.")

    client = load_gemini_client()
    print("Answer generation service initialized.")

    print("\nMedRAG components loaded successfully.")

    return {
        "chunks": chunks,
        "embeddings": embeddings,
        "bm25": bm25,
        "embedding_model": embedding_model,
        "reranker": reranker,
        "client": client
    }

def retrieve_by_domain(question, domain, app, top_k=5, candidate_k=10, rrf_k=60):
    chunks = app["chunks"]
    embeddings = app["embeddings"]
    bm25 = app["bm25"]
    embedding_model = app["embedding_model"]
    reranker = app["reranker"]

    # 1. Restrict retrieval to the selected medical domain
    eligible_indices = np.array([
        i for i, chunk in enumerate(chunks)
        if chunk["domain"] == domain
    ])

    if len(eligible_indices) == 0:
        raise ValueError(f"No chunks found for domain: {domain}")

    # 2. Semantic retrieval
    query_embedding = embedding_model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    semantic_scores = np.dot(embeddings, query_embedding)

    semantic_indices = eligible_indices[
        np.argsort(semantic_scores[eligible_indices])[::-1][:candidate_k]
    ]

    # 3. BM25 retrieval
    query_tokens = tokenize(question)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = eligible_indices[
        np.argsort(bm25_scores[eligible_indices])[::-1][:candidate_k]
    ]

    # 4. Reciprocal Rank Fusion
    rrf_scores = {}

    for rank, idx in enumerate(semantic_indices, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (rrf_k + rank)

    for rank, idx in enumerate(bm25_indices, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (rrf_k + rank)

    rrf_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # 5. Cross-Encoder reranking
    pairs = [
        (question, chunks[idx]["text"])
        for idx in rrf_indices
    ]

    cross_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(rrf_indices, cross_scores),
        key=lambda item: item[1],
        reverse=True
    )

    return reranked[:top_k]

def build_context(retrieved_results, app):
    context = []

    for idx, score in retrieved_results:
        chunk = app["chunks"][idx]

        context.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "domain": chunk["domain"],
            "pdf_page": chunk["pdf_page"],
            "text": chunk["text"],
            "retrieval_score": float(score)
        })

    return context

def generate_answer(question, context, app):

    client = app["client"]

    evidence = ""

    for i, item in enumerate(context, start=1):
        evidence += f"""
SOURCE {i}
Document: {item['document']}
PDF Page: {item['pdf_page']}
Chunk ID: {item['chunk_id']}

Passage:
{item['text']}

-------------------------
"""

    prompt = f"""
You are MedRAG, a medical guideline evidence assistant.

Your task is to answer questions using ONLY the supplied guideline passages.

STRICT RULES:

1. Use only information explicitly supported by the supplied passages.
2. Do not use outside medical knowledge.
3. Do not invent recommendations, dosages, thresholds, or classifications.
4. Preserve clinical qualifiers, units, and recommendation wording.
5. Distinguish formal recommendations from supportive text and incidental mentions.
6. Do not treat evidence about a complication as a general treatment recommendation.
7. If the evidence does not directly answer the question, clearly state:

   "Insufficient evidence in the retrieved guideline passages to answer this question."

8. Cite every important factual claim using the source document and PDF page.
9. If sources disagree or cover different contexts, explain the distinction.
10. This is an educational guideline evidence tool, not a substitute for
    professional medical judgment.

USER QUESTION:
{question}

RETRIEVED GUIDELINE EVIDENCE:
{evidence}

Write a clear, structured answer with source citations.
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text

def medrag_answer(question, domain, app):

    # Step 1: Retrieve relevant evidence
    retrieved_results = retrieve_by_domain(
        question=question,
        domain=domain,
        app=app,
        top_k=5
    )

    # Step 2: Build evidence context
    context = build_context(retrieved_results, app)

    # Step 3: Generate grounded answer
    answer = generate_answer(
        question=question,
        context=context,
        app=app
    )

    return {
        "question": question,
        "domain": domain,
        "answer": answer,
        "sources": context
    }

def detect_domain(question, app):

    embedding_model = app["embedding_model"]

    domain_profiles = {
        "malaria": [
            "WHO malaria guidelines, malaria prevention and control",
            "Plasmodium parasites, malaria diagnosis and treatment",
            "Malaria vaccines including RTS,S and R21",
            "Antimalarial medicines, mosquito control and malaria transmission"
        ],
        "heart_failure": [
            "Heart failure guidelines, HFrEF and reduced ejection fraction",
            "Heart failure medications including ARNI, ACE inhibitors and ARBs",
            "Beta blockers, mineralocorticoid receptor antagonists and SGLT2 inhibitors",
            "NYHA classification, eGFR, potassium and cardiovascular outcomes in heart failure"
        ]
    }

    query_vector = embedding_model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = {}

    for domain, descriptions in domain_profiles.items():

        profile_vectors = embedding_model.encode(
            descriptions,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        similarities = profile_vectors @ query_vector

        # Average the two strongest profile matches
        scores[domain] = float(
            np.mean(np.sort(similarities)[-2:])
        )

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_domain, best_score = ranked[0]
    second_score = ranked[1][1]

    margin = best_score - second_score

    print("\nDomain classification scores:")
    for domain, score in ranked:
        print(f"{domain}: {score:.4f}")

    # Conservative ambiguity check; these are heuristic
    # similarity scores, not calibrated probabilities.
    if best_score < 0.25 or margin < 0.025:
        return None

    return best_domain

def main():

    print("\n" + "=" * 55)
    print(" MEDRAG")
    print(" Medical Guideline Evidence Assistant")
    print("=" * 55)

    app = initialize()

    print("\nMedRAG is ready.")
    print("Ask a question from either supported guideline.")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() == "exit":
            print("\nThank you for using MedRAG.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            # Automatically identify the guideline domain
            domain = detect_domain(question, app)

            if domain is None:
                print(
                    "\nI could not confidently identify the guideline domain."
                )
                print("Please clarify whether your question concerns malaria or heart failure.")
                continue

            guideline_names = {
                "malaria": "WHO Malaria Guidelines (2025)",
                "heart_failure": "AHA/ACC/HFSA Heart Failure Guidelines (2022)"
            }

            print(f"\nDetected domain: {guideline_names[domain]}")
            print("Searching guideline evidence...")

            result = medrag_answer(
                question=question,
                domain=domain,
                app=app
            )

            print("\n" + "=" * 55)
            print("MEDRAG ANSWER")
            print("=" * 55)
            print(result["answer"])

            print("\nSOURCES RETRIEVED")

            for source in result["sources"]:
                print(
                    f"- {source['document']} | "
                    f"PDF Page: {source['pdf_page']} | "
                    f"Chunk: {source['chunk_id']}"
                )

            print("=" * 55)

        except Exception as error:
            print(f"\nUnable to process question: {error}")
if __name__ == "__main__":
    main()
