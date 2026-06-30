import sys
import re
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import fitz
from langchain.text_splitter import RecursiveCharacterTextSplitter

from utils.logger import get_logger
from utils.text_utils import process_text, detect_language
from config import get_settings

logger   = get_logger("ingest")
settings = get_settings()

FIX_URDU = False


def load_pdf(pdf_path: Path) -> list[dict]:
    pages = []
    try:
        doc = fitz.open(pdf_path)
        logger.info(f"Opened PDF: {pdf_path.name} | Pages: {len(doc)}")

        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            if not raw_text.strip():
                logger.debug(f"Skipping empty page {page_num} in {pdf_path.name}")
                continue
            pages.append({
                "text"  : raw_text,
                "source": pdf_path.name,
                "page"  : page_num
            })

        doc.close()
        logger.info(f"Extracted {len(pages)} non-empty pages from {pdf_path.name}")

    except Exception as e:
        logger.error(f"Failed to load PDF {pdf_path.name}: {e}")

    return pages


def detect_document_language(pages: list[dict]) -> str:
    sample_text = " ".join([p["text"] for p in pages[:3]])
    lang        = detect_language(sample_text)

    if lang == "mixed":
        urdu_chars  = len(re.findall(r'[\u0600-\u06FF]', sample_text))
        latin_chars = len(re.findall(r'[a-zA-Z]', sample_text))
        lang = "urdu" if urdu_chars > latin_chars else "english"
        logger.info(f"Mixed resolved to: {lang} (urdu: {urdu_chars}, latin: {latin_chars})")

    return lang


def process_pages(pages: list[dict], doc_language: str) -> list[dict]:
    processed = []

    for page in pages:
        result = process_text(page["text"], doc_language=doc_language, fix_urdu=FIX_URDU)

        if not result["text"].strip():
            logger.debug(f"Page {page['page']} of {page['source']} empty after cleaning")
            continue

        processed.append({
            "text"    : result["text"],
            "language": result["language"],
            "source"  : page["source"],
            "page"    : page["page"]
        })

    logger.info(f"Processed {len(processed)} pages successfully")
    return processed


def chunk_pages(pages: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = settings.chunk_size,
        chunk_overlap = settings.chunk_overlap,
        separators    = ["\n\n", "\n", "۔", ".", " ", ""]
    )

    all_chunks = []
    chunk_id   = 0

    for page in pages:
        splits = splitter.split_text(page["text"])

        for split in splits:
            if not split.strip():
                continue
            all_chunks.append({
                "chunk_id": chunk_id,
                "text"    : split,
                "language": page["language"],
                "source"  : page["source"],
                "page"    : page["page"]
            })
            chunk_id += 1

    logger.info(f"Created {len(all_chunks)} chunks total")
    return all_chunks


def save_chunks(chunks: list[dict], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def main():
    logger.info("═" * 50)
    logger.info("Starting ingestion pipeline")
    logger.info("═" * 50)

    pdf_files = list(settings.docs_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDFs found in '{settings.docs_dir}/' — add some and try again")
        return

    logger.info(f"Found {len(pdf_files)} PDF(s): {[f.name for f in pdf_files]}")

    all_pages = []

    for pdf_path in pdf_files:
        logger.info(f"─── Processing: {pdf_path.name}")

        pages = load_pdf(pdf_path)
        if not pages:
            logger.warning(f"No text extracted from {pdf_path.name} — skipping")
            continue

        doc_language = detect_document_language(pages)
        logger.info(f"Document language: {doc_language} | File: {pdf_path.name}")

        pages = process_pages(pages, doc_language)
        all_pages.extend(pages)

    if not all_pages:
        logger.warning("No pages to process — check your PDFs")
        return

    all_chunks = chunk_pages(all_pages)
    save_chunks(all_chunks, settings.chunks_file)

    logger.info("═" * 50)
    logger.info(f"Ingestion complete — {len(all_chunks)} chunks ready")
    logger.info(f"Checkpoint saved to: {settings.chunks_file}")
    logger.info("═" * 50)


if __name__ == "__main__":
    main()