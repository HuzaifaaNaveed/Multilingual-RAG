import os
os.environ["ANONYMIZED_TELEMETRY"] = "false"

import sys
from pathlib import Path
_HERE = Path(__file__).parent
sys.path.append(str(_HERE.parent))
sys.path.append(str(_HERE))

import asyncio
from functools import partial
from openai import OpenAI
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from utils.logger import get_logger
from utils.text_utils import detect_language
from utils.rag_utils import THRESHOLDS, NO_CONTEXT_RESPONSE, generate
from retrieve import load_model, load_collection, retrieve
from config import get_settings

logger   = get_logger("app")
settings = get_settings()
load_dotenv()

app = FastAPI(title="Guftagu — Multilingual RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


client     = None
model      = None
collection = None


@app.on_event("startup")
async def startup():
    global client, model, collection

    logger.info("Starting up Guftagu server...")

    api_key = settings.openrouter_api_key
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY missing — add it to your .env file")

    client = OpenAI(api_key=api_key, base_url=settings.openrouter_base_url)

    loop       = asyncio.get_event_loop()
    model      = await loop.run_in_executor(None, load_model, settings.embedding_model)
    collection = await loop.run_in_executor(
        None, load_collection, settings.vector_store_dir, settings.collection_name
    )

    if collection is None:
        raise RuntimeError("Vector store not found — run embed.py first")

    logger.info("Server ready")


@app.post("/api/query")
async def query_endpoint(request: QueryRequest):
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    logger.info(f"Received query: {query!r}")

    try:
        loop           = asyncio.get_event_loop()
        query_language = detect_language(query)
        threshold      = THRESHOLDS.get(query_language, 0.30)

        chunks = await loop.run_in_executor(
            None, partial(retrieve, query, model, collection,
                          settings.top_k, threshold)
        )

        if not chunks:
            logger.warning("No relevant chunks found")
            return {
                "answer"      : NO_CONTEXT_RESPONSE,
                "citations"   : "",
                "language"    : query_language,
                "had_context" : False,
            }

        result = await loop.run_in_executor(
            None, partial(generate, query, chunks, query_language, client)
        )

        logger.info(f"Answered | language: {query_language} | chunks: {len(chunks)}")

        return {
            "answer"      : result["answer"],
            "citations"   : result["citations"],
            "language"    : query_language,
            "had_context" : result["had_context"],
        }

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.model}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)