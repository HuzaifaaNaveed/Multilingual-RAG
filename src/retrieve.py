import os
os.environ["ANONYMIZED_TELEMETRY"] = "false"

import sys
from pathlib import Path
_HERE = Path(__file__).parent
sys.path.append(str(_HERE.parent))
sys.path.append(str(_HERE))

import json
import numpy as np
from rank_bm25 import BM25Okapi
import chromadb
from chromadb.config import Settings as ChromaSettings
from FlagEmbedding import BGEM3FlagModel

from utils.logger import get_logger
from config import get_settings

logger   = get_logger("retrieve")
settings = get_settings()


def load_model(model_name: str) -> BGEM3FlagModel:
    logger.info(f"Loading embedding model: {model_name}")
    model = BGEM3FlagModel(model_name, use_fp16=True)
    logger.info("Model loaded")
    return model


def load_collection(vector_store_dir: Path, collection_name: str):
    if not vector_store_dir.exists():
        logger.error(f"Vector store not found at: {vector_store_dir}")
        return None
    client = chromadb.PersistentClient(
        path     = str(vector_store_dir),
        settings = ChromaSettings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(name=collection_name)
        logger.info(f"Collection '{collection_name}' loaded | Vectors: {collection.count()}")
        return collection
    except Exception as e:
        logger.error(f"Collection '{collection_name}' not found: {e}")
        return None


def build_bm25_index(collection) -> tuple[BM25Okapi, list[str]]:
    """Pull all docs from ChromaDB and build an in-memory BM25 index."""
    results   = collection.get(include=["documents"])
    documents = results["documents"]
    ids       = results["ids"]

    tokenized = [doc.split() for doc in documents]
    bm25      = BM25Okapi(tokenized)

    logger.info(f"Built BM25 index over {len(documents)} documents")
    return bm25, ids


def retrieve(query: str, model: BGEM3FlagModel, collection,
             top_k: int = None, min_relevance: float = None) -> list[dict]:

    top_k         = top_k or settings.top_k
    min_relevance = min_relevance or settings.min_relevance_unknown

    if not query or not query.strip():
        logger.warning("Empty query — returning no results")
        return []

    logger.info(f"Query: {query!r}")

    # ── Stage 1: dense retrieval ──────────────────────────────
    output       = model.encode(query, return_dense=True, return_sparse=False, return_colbert_vecs=False)
    query_vector = output["dense_vecs"].tolist()

    # Fetch more candidates than top_k so BM25 reranking has room to work
    n_candidates = min(top_k * 4, collection.count())

    dense_results = collection.query(
        query_embeddings = [query_vector],
        n_results        = n_candidates,
        include          = ["documents", "metadatas", "distances"]
    )

    candidate_docs  = dense_results["documents"][0]
    candidate_metas = dense_results["metadatas"][0]
    candidate_dists = dense_results["distances"][0]
    candidate_ids   = dense_results["ids"][0]

    # Convert cosine distance → similarity score [0, 1]
    dense_scores = [1.0 - d for d in candidate_dists]

    # ── Stage 2: BM25 over candidates only ───────────────────
    tokenized_candidates = [doc.split() for doc in candidate_docs]
    bm25                 = BM25Okapi(tokenized_candidates)
    bm25_raw             = bm25.get_scores(query.split())

    # Normalise BM25 scores to [0, 1]
    bm25_max    = bm25_raw.max() if bm25_raw.max() > 0 else 1.0
    bm25_scores = bm25_raw / bm25_max

    # ── Stage 3: combine scores ───────────────────────────────
    combined = [
        (settings.dense_weight * d) + (settings.bm25_weight * b)
        for d, b in zip(dense_scores, bm25_scores)
    ]

    # ── Stage 4: filter and sort ──────────────────────────────
    chunks = []
    for doc, meta, score, chunk_id in sorted(
        zip(candidate_docs, candidate_metas, combined, candidate_ids),
        key=lambda x: x[2], reverse=True
    ):
        if score < min_relevance:
            continue
        chunks.append({
            "text"    : doc,
            "source"  : meta["source"],
            "page"    : meta["page"],
            "language": meta["language"],
            "score"   : round(score, 4),
            "chunk_id": chunk_id,
        })
        if len(chunks) >= top_k:
            break

    if not chunks:
        logger.warning(f"No chunks above threshold {min_relevance}")
        return []

    logger.info(f"Retrieved {len(chunks)} chunks (dense+BM25 hybrid)")
    for i, c in enumerate(chunks, 1):
        logger.debug(f"  [{i}] score={c['score']} | {c['source']} p{c['page']} | {c['text'][:60]!r}...")

    return chunks


def format_for_display(chunks: list[dict]) -> str:
    if not chunks:
        return "No relevant chunks found."
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"── Chunk {i} ─────────────────────────────")
        lines.append(f"Score   : {c['score']}")
        lines.append(f"Source  : {c['source']}  (page {c['page']})")
        lines.append(f"Language: {c['language']}")
        lines.append(f"Text    : {c['text'][:200]}{'...' if len(c['text']) > 200 else ''}")
        lines.append("")
    return "\n".join(lines)


def main():
    logger.info("═" * 50)
    logger.info("Retrieval smoke test")
    logger.info("═" * 50)

    model      = load_model(settings.embedding_model)
    collection = load_collection(settings.vector_store_dir, settings.collection_name)

    if collection is None:
        return

    test_queries = [
        "What is the main topic of the document?",
        "دستاویز کا بنیادی موضوع کیا ہے؟",
        "document mein kya likha hai?",
    ]

    for query in test_queries:
        logger.info(f"\n{'─' * 50}")
        chunks = retrieve(query, model, collection)
        print(format_for_display(chunks))


if __name__ == "__main__":
    main()