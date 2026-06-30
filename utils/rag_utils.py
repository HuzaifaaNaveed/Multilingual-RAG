import time
from openai import OpenAI
from utils.logger import get_logger
from config import get_settings

logger   = get_logger("rag_utils")
settings = get_settings()

NO_CONTEXT_RESPONSE = (
    "I could not find any relevant information in the documents to answer your question. "
    "/ مجھے آپ کے سوال کا جواب دستاویزات میں نہیں ملا۔"
)

SYSTEM_PROMPTS = {
    "english": """LANGUAGE RULE: You MUST respond in English only. No exceptions.

You are a precise assistant. Answer using ONLY the provided context.
Think carefully — the context may contain information from multiple sources.
If the context does not contain information relevant to the question, reply with exactly:
"I cannot answer this question from the available documents."
Do not guess. Do not use outside knowledge. Be concise.""",

    "urdu": """زبان کا اصول: آپ کو صرف اردو میں جواب دینا ہے۔ کوئی استثنا نہیں۔

آپ ایک درست اسسٹنٹ ہیں۔ صرف فراہم کردہ سیاق و سباق سے جواب دیں۔
اگر سیاق و سباق سوال سے متعلق نہیں ہے تو بالکل یہ جواب دیں:
"میں دستیاب دستاویزات سے اس سوال کا جواب نہیں دے سکتا۔"
اندازہ نہ لگائیں۔ بیرونی معلومات استعمال نہ کریں۔ مختصر رہیں۔""",

    "roman_urdu": """LANGUAGE RULE: You MUST respond in Roman Urdu only.

You are a precise assistant. Answer using ONLY the provided context.
If the context does not contain information relevant to the question, reply with exactly:
"Main available documents se is sawal ka jawab nahi de sakta."
Do not guess. Do not use outside knowledge. Be concise.""",

    "unknown": """You are a precise assistant. Answer using ONLY the provided context.
If the context does not contain information relevant to the question, say so clearly.
Do not guess. Do not use outside knowledge. Be concise.""",
}

THRESHOLDS = {
    "english"    : settings.min_relevance_english,
    "urdu"       : settings.min_relevance_urdu,
    "roman_urdu" : settings.min_relevance_roman_urdu,
    "unknown"    : settings.min_relevance_unknown,
}


def build_context_block(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}: {chunk['source']}, Page {chunk['page']}]\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def call_llm(query: str, chunks: list[dict], query_language: str, client: OpenAI) -> str:
    context_block = build_context_block(chunks)
    system_prompt = SYSTEM_PROMPTS.get(query_language, SYSTEM_PROMPTS["unknown"])
    user_message  = f"Context:\n{context_block}\n\nQuestion: {query}"

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model       = settings.model,
                max_tokens  = settings.max_tokens,
                temperature = settings.temperature,
                messages    = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ]
            )
            answer = response.choices[0].message.content.strip()
            logger.info(f"LLM response | tokens: {response.usage.total_tokens if response.usage else 'unknown'}")
            return answer

        except Exception as e:
            if "429" in str(e) and attempt < 2:
                wait = 15 * (attempt + 1)
                logger.warning(f"Rate limited — waiting {wait}s (attempt {attempt + 1}/3)")
                time.sleep(wait)
            else:
                logger.error(f"LLM call failed: {e}")
                raise


def format_citations(chunks: list[dict]) -> str:
    seen      = set()
    citations = []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            citations.append(f"  • {c['source']} — page {c['page']}")
    return "\n".join(citations)


def generate(query: str, chunks: list[dict], query_language: str, client: OpenAI) -> dict:
    if not chunks:
        return {"answer": NO_CONTEXT_RESPONSE, "citations": "", "had_context": False}

    answer    = call_llm(query, chunks, query_language, client)
    citations = format_citations(chunks)
    return {"answer": answer, "citations": citations, "had_context": True}