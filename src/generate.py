import sys
from pathlib import Path

_HERE = Path(__file__).parent
sys.path.append(str(_HERE.parent))
sys.path.append(str(_HERE))

import time
from openai import OpenAI
from dotenv import load_dotenv

from utils.logger import get_logger
from utils.text_utils import detect_language
from utils.rag_utils import THRESHOLDS, generate
from retrieve import load_model, load_collection, retrieve
from config import get_settings

logger   = get_logger("generate")
settings = get_settings()
load_dotenv()

RESULTS_FILE = Path("sampleResults.txt")


def get_client() -> OpenAI:
    return OpenAI(
        api_key  = settings.openrouter_api_key,
        base_url = settings.openrouter_base_url,
    )


def save_result(query: str, result: dict, output_file: Path) -> None:
    with open(output_file, "a", encoding="utf-8") as f:
        f.write("═" * 60 + "\n")
        f.write(f"Query    : {query}\n")
        f.write(f"Context  : {'yes' if result['had_context'] else 'no'}\n")
        f.write(f"\nAnswer:\n{result['answer']}\n")
        if result["citations"]:
            f.write(f"\nSources:\n{result['citations']}\n")
        f.write("\n")


def main():
    logger.info("═" * 50)
    logger.info("Generation smoke test")
    logger.info("═" * 50)

    RESULTS_FILE.unlink(missing_ok=True)

    client     = get_client()
    model      = load_model(settings.embedding_model)
    collection = load_collection(settings.vector_store_dir, settings.collection_name)

    if collection is None:
        return

    test_queries = [
        "What is the main topic of the document?",
        # "دستاویز کا بنیادی موضوع کیا ہے؟",
        # "document mein kya likha hai?",
    ]

    for i, query in enumerate(test_queries):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"Query: {query!r}")

        query_language = detect_language(query)
        threshold      = THRESHOLDS.get(query_language, 0.30)
        chunks         = retrieve(query, model, collection, min_relevance=threshold)
        result         = generate(query, chunks, query_language, client)

        save_result(query, result, RESULTS_FILE)
        logger.info(f"Result saved to {RESULTS_FILE}")

        if i < len(test_queries) - 1:
            logger.info("Waiting 15s before next query...")
            time.sleep(15)

    logger.info("═" * 50)
    logger.info(f"All results saved to {RESULTS_FILE}")
    logger.info("═" * 50)


if __name__ == "__main__":
    main()