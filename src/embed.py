import os
os.environ["ANONYMIZED_TELEMETRY"] = "false"

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import chromadb
from chromadb.config import Settings as ChromaSettings
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm

from utils.logger import get_logger
from config import get_settings

logger   = get_logger("embed")
settings = get_settings()

BATCH_SIZE = 12   # BGE-M3 is heavier than mpnet — smaller batches prevent OOM


def load_chunks(chunks_path: Path) -> list[dict]:
    if not chunks_path.exists():
        logger.error(f"Chunks file not found: {chunks_path}")
        logger.error("Run ingest.py first to generate chunks.json")
        return []
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    logger.info(f"Loaded {len(chunks)} chunks from {chunks_path}")
    return chunks


def load_model(model_name: str) -> BGEM3FlagModel:
    logger.info(f"Loading embedding model: {model_name}")
    logger.info("(First run downloads ~2GB — subsequent runs use cache)")
    model = BGEM3FlagModel(
        model_name,
        use_fp16=True,
        use_onnx=False,      # skip the ONNX download entirely
    )
    logger.info("Model loaded successfully")
    return model


def get_or_create_collection(vector_store_dir: Path, collection_name: str) -> tuple:
    vector_store_dir.mkdir(exist_ok=True)
    client = chromadb.PersistentClient(
        path     = str(vector_store_dir),
        settings = ChromaSettings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name     = collection_name,
        metadata = {"hnsw:space": "cosine"}
    )
    logger.info(f"Collection '{collection_name}' ready | Existing vectors: {collection.count()}")
    return client, collection


def get_already_embedded_ids(collection) -> set[str]:
    if collection.count() == 0:
        return set()
    results  = collection.get(include=[])
    existing = set(results["ids"])
    logger.info(f"Found {len(existing)} already-embedded chunks — will skip them")
    return existing


def embed_and_store(chunks: list[dict], model: BGEM3FlagModel,
                    collection, existing_ids: set[str]) -> None:
    new_chunks = [c for c in chunks if str(c["chunk_id"]) not in existing_ids]

    if not new_chunks:
        logger.info("All chunks already embedded — nothing to do!")
        return

    logger.info(f"Embedding {len(new_chunks)} new chunks "
                f"(skipping {len(chunks) - len(new_chunks)} already done)")

    for batch_start in tqdm(range(0, len(new_chunks), BATCH_SIZE),
                            desc="Embedding batches", unit="batch"):

        batch     = new_chunks[batch_start : batch_start + BATCH_SIZE]
        texts     = [c["text"]          for c in batch]
        ids       = [str(c["chunk_id"]) for c in batch]
        metadatas = [
            {"source": c["source"], "page": c["page"], "language": c["language"]}
            for c in batch
        ]

        # BGE-M3 returns a dict — we want the dense vectors
        output     = model.encode(texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        embeddings = output["dense_vecs"].tolist()

        collection.add(
            ids        = ids,
            embeddings = embeddings,
            documents  = texts,
            metadatas  = metadatas
        )

    logger.info(f"Stored {len(new_chunks)} new vectors in ChromaDB")


def main():
    logger.info("═" * 50)
    logger.info("Starting embedding pipeline")
    logger.info("═" * 50)

    chunks = load_chunks(settings.chunks_file)
    if not chunks:
        return

    model = load_model(settings.embedding_model)
    _, collection = get_or_create_collection(settings.vector_store_dir, settings.collection_name)
    existing_ids  = get_already_embedded_ids(collection)
    embed_and_store(chunks, model, collection, existing_ids)

    logger.info("═" * 50)
    logger.info(f"Embedding complete — {collection.count()} total vectors in store")
    logger.info(f"Vector store: {settings.vector_store_dir.resolve()}")
    logger.info("═" * 50)


if __name__ == "__main__":
    main()